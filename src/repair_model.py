#!/usr/bin/env python3
"""Repair OpenMVS orange texture holes and embed JPEG textures in a GLB.

Requires NumPy and Pillow. No previews, reports or sampling caches are written.
Example: python repair_model.py LEC.glb --convert-source-png --remove-source-png
JPEG is lossy; default quality 95, full color resolution (subsampling=0).
Supports static OpenMVS triangle meshes with POSITION and TEXCOORD_0.
"""
import argparse
import base64
import copy
import io
import itertools
import json
import os
from pathlib import Path
import struct
import tempfile
from urllib.parse import unquote
import numpy as np
from PIL import Image

def orange_mask(a):
    # The atlas contains small variations around the filler RGB, including
    # RGB(255,134,39) and compression/seam correction fringes.
    r,g,b=a[:,:,0],a[:,:,1],a[:,:,2]
    return (r>=235)&(g>=85)&(g<=175)&(b<=95)&(r.astype(np.int16)-g>=65)

def fill_padding(a):
    mask=orange_mask(a)
    h,w=mask.shape
    if not mask.any(): return a.copy(),mask,0
    if mask.all(): raise ValueError("Entire texture is orange: no valid donor pixels")
    # Exact nearest neighbour for the Manhattan distance. Every replacement is
    # copied from an original valid texel, never from synthesized image content.
    cols=np.arange(w,dtype=np.int32)[None,:]
    left=np.maximum.accumulate(np.where(~mask,cols,-w),axis=1)
    right=np.minimum.accumulate(np.where(~mask,cols,2*w)[:,::-1],axis=1)[:,::-1]
    dl=cols-left; dr=right-cols
    nearest=np.where(dl<=dr,left,right)
    dist=np.minimum(dl,dr).astype(np.int32)
    # A row without a donor must start beyond any valid Manhattan distance.
    dist[mask.all(axis=1)] = h + w
    source=np.clip(nearest,0,w-1).astype(np.int32)
    source+=np.arange(h,dtype=np.int32)[:,None]*w
    del left,right,nearest,dl,dr
    for y in range(1,h):
        better=dist[y-1]+1<dist[y]
        dist[y,better]=dist[y-1,better]+1
        source[y,better]=source[y-1,better]
    for y in range(h-2,-1,-1):
        better=dist[y+1]+1<dist[y]
        dist[y,better]=dist[y+1,better]+1
        source[y,better]=source[y+1,better]
    result=a.copy()
    # Work by rows to bound temporary allocation.
    flat=a.reshape(-1,a.shape[2])
    for y in range(h):
        result[y,mask[y]]=flat[source[y,mask[y]]]
    assert np.array_equal(result[~mask],a[~mask])
    assert not np.any(orange_mask(result))
    return result,mask,int(dist[mask].max())


def prepare(doc, accessor, cell):
    positions=[];uvs=[];materials=[];missing=[];original=[]
    for p in doc['meshes'][0]['primitives']:
        f=accessor(p['indices']).reshape(-1,3); xyz=accessor(p['attributes']['POSITION'])[f];uv=accessor(p['attributes']['TEXCOORD_0'])[f]
        bad=np.ptp(uv,axis=1).max(1)<1e-7
        original.append((p,f,bad));missing.extend(xyz[bad])
        positions.append(xyz[~bad]);uvs.append(uv[~bad]);materials.extend([p['material']]*int((~bad).sum()))
    if not missing: return original,{}, {"missing_triangles":0}
    xyz=np.concatenate(positions);uv=np.concatenate(uvs);materials=np.array(materials);centers=xyz.mean(1)
    normals=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-15)
    grid={}
    for i,key in enumerate(np.floor(centers/cell).astype(int)):grid.setdefault(tuple(key),[]).append(i)
    repairs={};distances=[];perms=np.array(list(itertools.permutations(range(3))))
    for tri in missing:
        center=tri.mean(0);key=np.floor(center/cell).astype(int);candidates=[]
        for radius in range(1,15):
            candidates=[idx for offset in itertools.product(range(-radius,radius+1),repeat=3) for idx in grid.get(tuple(key+offset),[])]
            if len(candidates)>=12:break
        if not candidates: raise ValueError("No nearby textured donor: adjust --search-cell")
        ids=np.array(candidates);d2=((centers[ids]-center)**2).sum(1)
        normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);normal/=max(np.linalg.norm(normal),1e-15)
        alignment=np.abs(normals[ids]@normal)
        score=d2+(cell**2)*(1-alignment)**2
        donor=ids[np.argmin(score)]
        local=tri-center;local/=max(np.linalg.norm(local),1e-15)
        other=xyz[donor]-centers[donor];other/=max(np.linalg.norm(other),1e-15)
        perm=perms[np.argmin(((other[perms]-local)**2).sum((1,2)))]
        repairs.setdefault(int(materials[donor]),[]).append((tri,uv[donor][perm]))
        distances.append(float(np.linalg.norm(center-centers[donor])))
    return original,repairs,{'missing_triangles':len(missing),'donor_centroid_distance_median_model_units':float(np.median(distances)),'donor_centroid_distance_max_model_units':max(distances),'method':'Copy spatially nearby textured triangle UVs, prioritize parallel surfaces, align vertex order in 3D'}

def apply(fixed,out,prepared):
    original,repairs,report=prepared
    def add(a,kind,ctype):
        raw=a.tobytes();vi=len(fixed['bufferViews']);fixed['bufferViews'].append({'buffer':0,'byteOffset':out.tell(),'byteLength':len(raw)});out.write(raw);out.write(b'\0'*((-out.tell())%4))
        ai=len(fixed['accessors']);acc={'bufferView':vi,'componentType':ctype,'count':len(a),'type':kind}
        if kind=='VEC3':acc.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        fixed['accessors'].append(acc);return ai
    for i,(p,faces,bad) in enumerate(original):
        if bad.any():fixed['meshes'][0]['primitives'][i]['indices']=add(faces[~bad].astype('<u4').reshape(-1),'SCALAR',5125)
    for material,pairs in repairs.items():
        xyz=np.array([p[0] for p in pairs],dtype='<f4').reshape(-1,3);uv=np.array([p[1] for p in pairs],dtype='<f4').reshape(-1,2)
        pa=add(xyz,'VEC3',5126);ua=add(uv,'VEC2',5126);ia=add(np.arange(len(xyz),dtype='<u4'),'SCALAR',5125)
        fixed['meshes'][0]['primitives'].append({'attributes':{'POSITION':pa,'TEXCOORD_0':ua},'indices':ia,'material':material,'mode':4})
    assert sum(len(f) for _,f,_ in original)==sum(int((~bad).sum()) for _,_,bad in original)+sum(len(pairs) for pairs in repairs.values())
    return report


def read_model(path):
    data=path.read_bytes()
    magic,version,total=struct.unpack_from('<III',data)
    if (magic,version,total)!=(0x46546C67,2,len(data)):
        raise ValueError('Invalid GLB header')
    model=None;binary=b'';offset=12
    while offset<len(data):
        size,kind=struct.unpack_from('<II',data,offset);offset+=8
        chunk=data[offset:offset+size];offset+=size
        if kind==0x4E4F534A:model=json.loads(chunk)
        elif kind==0x004E4942:binary=chunk
    if model is None:raise ValueError('Missing GLB JSON')
    def resource(uri):
        if uri.startswith('data:'):
            return base64.b64decode(uri.split(',',1)[1])
        if '://' in uri:raise ValueError('Remote resources are unsupported')
        return (path.parent/unquote(uri)).read_bytes()
    buffers=[resource(b['uri']) if 'uri' in b else binary for b in model['buffers']]
    for b,raw in zip(model['buffers'],buffers):
        if len(raw)<b['byteLength']:raise ValueError('Truncated buffer')
    return model,buffers,resource


def get_accessor(model,buffers,index):
    a=model['accessors'][index]
    if 'sparse' in a:raise ValueError('Sparse accessors are unsupported')
    view=model['bufferViews'][a['bufferView']]
    dtype=np.dtype({5126:'<f4',5125:'<u4',5123:'<u2',5121:'u1'}[a['componentType']])
    width={'VEC3':3,'VEC2':2,'SCALAR':1}[a['type']]
    return np.ndarray((a['count'],width),dtype=dtype,buffer=buffers[view['buffer']],
        offset=view.get('byteOffset',0)+a.get('byteOffset',0),
        strides=(view.get('byteStride',width*dtype.itemsize),dtype.itemsize))


def image_bytes(entry,model,buffers,resource):
    if 'uri' in entry:return resource(entry['uri'])
    v=model['bufferViews'][entry['bufferView']];start=v.get('byteOffset',0)
    return buffers[v['buffer']][start:start+v['byteLength']]


def jpeg_bytes(image,quality):
    if 'A' in image.getbands() and image.getchannel('A').getextrema()!=(255,255):
        raise ValueError('JPEG cannot preserve transparency')
    result=io.BytesIO()
    image.convert('RGB').save(result,format='JPEG',quality=quality,subsampling=0)
    raw=result.getvalue()
    with Image.open(io.BytesIO(raw)) as check:
        if check.size!=image.size:raise ValueError('JPEG dimensions changed')
        check.load()
    return raw


def pack_buffers(model,buffers):
    fixed=copy.deepcopy(model);out=io.BytesIO();offsets=[]
    for raw in buffers:
        offsets.append(out.tell());out.write(raw);out.write(b'\0'*((-out.tell())%4))
    for v in fixed['bufferViews']:
        v['byteOffset']=v.get('byteOffset',0)+offsets[v['buffer']];v['buffer']=0
    return fixed,out


def validate(path):
    model,buffers,resource=read_model(path)
    for v in model['bufferViews']:
        if v.get('byteOffset',0)+v['byteLength']>len(buffers[v['buffer']]):
            raise ValueError('Buffer view outside buffer')
    for entry in model.get('images',[]):
        with Image.open(io.BytesIO(image_bytes(entry,model,buffers,resource))) as im:im.load()
    for mesh in model.get('meshes',[]):
        for p in mesh['primitives']:
            count=model['accessors'][p['attributes']['POSITION']]['count']
            if 'indices' in p:
                indices=get_accessor(model,buffers,p['indices'])
                if indices.size and indices.max()>=count:raise ValueError('Invalid vertex index')
    return model,buffers


def write_model(path,model,payload):
    model['buffers']=[{'byteLength':len(payload)}]
    encoded=json.dumps(model,separators=(',',':')).encode('utf-8')
    encoded+=b' '*((-len(encoded))%4)
    # Atomic replacement; the temporary file is removed even on failure.
    fd,name=tempfile.mkstemp(prefix=path.stem+'_',suffix='.glb',dir=path.parent)
    temp=Path(name)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(struct.pack('<III',0x46546C67,2,28+len(encoded)+len(payload)))
            f.write(struct.pack('<II',len(encoded),0x4E4F534A));f.write(encoded)
            f.write(struct.pack('<II',len(payload),0x004E4942));f.write(payload)
        validate(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def convert_source(path,model,buffers,resource,quality,remove_png):
    converted=copy.deepcopy(model);sources=[]
    for entry in converted.get('images',[]):
        uri=entry.get('uri','')
        if not uri.lower().endswith('.png'):continue
        source=(path.parent/unquote(uri)).resolve()
        if source.parent!=path.parent:
            raise ValueError('Source PNG conversion requires textures beside the model')
        target=source.with_suffix('.jpg')
        if target.exists():raise FileExistsError(f'Refusing to overwrite existing texture: {target}')
        with Image.open(source) as im:raw=jpeg_bytes(im,quality)
        target.write_bytes(raw)
        entry['uri']=target.name
        if 'mimeType' in entry:entry['mimeType']='image/jpeg'
        sources.append(source)
    if not sources:return
    fixed,out=pack_buffers(converted,buffers)
    write_model(path,fixed,out.getbuffer())
    validate(path)
    if remove_png:
        for source in sources:source.unlink()
    print(f'Converted {len(sources)} source PNGs to JPG and updated {path.name}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('-o','--output',type=Path)
    parser.add_argument('--quality',type=int,default=95,help='JPEG quality, 1-100 (default: 95)')
    parser.add_argument('--search-cell',type=float,default=.04,help='Donor search distance in model units (LEC: 0.04)')
    parser.add_argument('--convert-source-png',action='store_true',help='Convert external source PNGs to JPG and update input GLB')
    parser.add_argument('--remove-source-png',action='store_true',help='Delete converted PNGs only after updated input GLB validates')
    args=parser.parse_args()
    if not 1<=args.quality<=100 or args.search_cell<=0:parser.error('Invalid quality or search cell')
    if args.remove_source_png and not args.convert_source_png:parser.error('--remove-source-png requires --convert-source-png')
    path=args.input.resolve();target=args.output.resolve() if args.output else path.with_name(path.stem+'_repaired.glb')
    if path==target:parser.error('Output must differ from input')
    model,buffers,resource=read_model(path)
    for p in model['meshes'][0]['primitives']:
        if p.get('mode',4)!=4 or set(p['attributes'])!={'POSITION','TEXCOORD_0'} or 'targets' in p:
            raise ValueError('Expected static OpenMVS triangles with POSITION and TEXCOORD_0 only')
        if model['accessors'][p['attributes']['TEXCOORD_0']]['componentType']!=5126:
            raise ValueError('Expected floating-point UVs')
    if model.get('skins') or model.get('animations'):raise ValueError('Animated models are unsupported')
    accessor=lambda index:get_accessor(model,buffers,index)
    prepared=prepare(model,accessor,args.search_cell)
    fixed,out=pack_buffers(model,buffers)
    report=apply(fixed,out,prepared)
    print(f'Repaired UVs: {report["missing_triangles"]} triangles',flush=True)
    for i,entry in enumerate(model['images']):
        with Image.open(io.BytesIO(image_bytes(entry,model,buffers,resource))) as im:
            if 'A' in im.getbands() and im.getchannel('A').getextrema()!=(255,255):raise ValueError('Transparent textures cannot become JPEG')
            a=np.array(im.convert('RGB'))
        repaired,mask,_=fill_padding(a)
        raw=jpeg_bytes(Image.fromarray(repaired),args.quality)
        view=len(fixed['bufferViews'])
        fixed['bufferViews'].append({'buffer':0,'byteOffset':out.tell(),'byteLength':len(raw)})
        out.write(raw);out.write(b'\0'*((-out.tell())%4))
        fixed['images'][i]={'name':entry.get('name',f'texture_{i}'),'bufferView':view,'mimeType':'image/jpeg'}
        print(f'Texture {i+1}/{len(model["images"])}: {a.shape[1]}x{a.shape[0]}, {len(raw)/1e6:.2f} MB',flush=True)
        del a,repaired,mask,raw
    # The original attribute buffers are unchanged; only missing-face UV assignments differ.
    write_model(target,fixed,out.getbuffer())
    print(f'Validated output: {target} ({target.stat().st_size/1e6:.2f} MB)',flush=True)
    if args.convert_source_png:convert_source(path,model,buffers,resource,args.quality,args.remove_source_png)


if __name__=='__main__':
    main()
