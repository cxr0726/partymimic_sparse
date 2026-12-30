import * as T from './three.module.js';

// One draw from the seed per property, never per timestep or draw call.
function randomSource(seed) {
  let x = seed >>> 0;
  return () => {
    x = (x + 0x6d2b79f5) | 0;
    let t = Math.imul(x ^ (x >>> 15), 1 | x);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function recipe(asset,seed) {
  const rng = randomSource(seed);
  const pick = choices => choices[seed ? Math.floor(rng()*choices.length) : 0];
  const range = (lo,hi) => seed ? lo + (hi-lo)*rng() : (lo+hi)/2;
  return {
    table: pick(['#ce9b64','#edd5ac','#9d6649','#ae8d72','#879c94','#a37955']),
    floor: pick(['#657784','#948779','#807b75','#9ca9ae','#535c63']),
    grain: pick(['oak','birch','matte']),
    tileSize: range(.38,.74),
    roughness: range(.42,.86),
    paint: pick({
      apple:['#ce3328','#be1f26','#e74d24','#af202c','#dc4329'],
      milk:['#e6c999','#e7ded0','#f2d394','#e2ceae'],
      can:['#ffffff','#ddeffd','#ffedcf','#d9f5e9'],
      bottle:['#ffffff','#f3e7e1','#e1f1ff','#ffeecc'],
    }[asset]),
    gloss: range(.25,.56),
    lamp: [range(-1.2,.8),range(-1.5,1.4),range(1.9,3.3)],
    lampColor: pick(['#fff4e4','#ecf1ff','#fff9f2','#ffead8']),
    key: range(1.5,2.6), fill: range(1.25,1.85),
    patternSeed: seed,
  };
}

function surface(style, isFloor) {
  const n = 512, pixels = new Uint8Array(n*n*4);
  const rand = randomSource(style.patternSeed ^ (isFloor ? 83 : 159));
  const phase = rand()*Math.PI*2;
  for(let y=0;y<n;y++) for(let x=0;x<n;x++) {
    const u = x/n*2*Math.PI, v = y/n*2*Math.PI;
    let l = 243 + 12*(rand()-.5);
    if (isFloor) {
      const x0=x%256, y0=y%256;
      if (x0<2 || y0<2) l-=38;
      if (x0===2 || y0===2) l+=9;
      l += 4*Math.sin(u+phase)*Math.cos(v);
    } else if (style.grain !== 'matte') {
      const g = v + .042*Math.sin(u+phase) + .022*Math.sin(3*v+u);
      const amp = style.grain==='oak' ? 1 : .58;
      l += amp*(5*Math.sin(21*g)+6*Math.sin(71*g+.5*Math.sin(u*4))+
        3*Math.cos(164*g)-12*Math.pow(.5+.5*Math.sin(16*g),8));
    }
    const i=(y*n+x)*4;
    pixels[i]=pixels[i+1]=pixels[i+2]=Math.min(255,l);
    pixels[i+3]=255;
  }
  const map = new T.DataTexture(pixels,n,n,T.RGBAFormat);
  map.colorSpace=T.SRGBColorSpace;
  map.wrapS=map.wrapT=T.RepeatWrapping;
  map.generateMipmaps=true;
  map.magFilter=T.LinearFilter;
  map.minFilter=T.LinearMipmapLinearFilter;
  if (isFloor) map.repeat.setScalar(60/(2*style.tileSize));
  map.needsUpdate=true;
  return map;
}

async function meshGeometry(item, binary) {
  if (item.role==='table') return new T.BoxGeometry(...item.size);
  if (item.role==='floor') return new T.PlaneGeometry(60,60);
  const geometry=new T.BufferGeometry();
  for (const key of ['position','normal','uv']) {
    if (item[key]) geometry.setAttribute(key,new T.BufferAttribute(
      new Float32Array(binary,...item[key]),key==='uv'?2:3));
  }
  geometry.setIndex(new T.BufferAttribute(new Uint32Array(binary,...item.indices),1));
  return geometry;
}

function applyTransform(object, values, offset) {
  const i=offset+3;
  object.matrix.set(
    values[i],values[i+1],values[i+2],values[offset],
    values[i+3],values[i+4],values[i+5],values[offset+1],
    values[i+6],values[i+7],values[i+8],values[offset+2], 0,0,0,1);
  object.matrixAutoUpdate=false;
  object.matrixWorldNeedsUpdate=true;
}

export async function create() {
  const [spec,binary,tracks]=await Promise.all([
    fetch('scene.json').then(r=>r.json()),fetch('model.bin').then(r=>r.arrayBuffer()),
    fetch('frames.bin').then(r=>r.arrayBuffer()).then(b=>new Float64Array(b))
  ]);
  const {width,height,fovy,near,far}=spec.camera;
  const camera=new T.PerspectiveCamera(fovy,width/height,near,far);
  const scene=new T.Scene();
  const renderer=new T.WebGLRenderer({antialias:false, alpha:false});
  renderer.setSize(width,height,false);
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  const gl=renderer.getContext();
  gl.disable(gl.DITHER);
  const debug = gl.getExtension('WEBGL_debug_renderer_info');
  const env={three:T.REVISION,renderer:gl.getParameter(debug.UNMASKED_RENDERER_WEBGL),
             samples:gl.getParameter(gl.SAMPLES)};
  const key=new T.DirectionalLight();
  const fill=new T.HemisphereLight(0xf6fbff,0xcac1b6);
  fill.position.set(0,0,1);
  key.castShadow=true;
  key.target.position.set(-.4,0,.46);
  Object.assign(key.shadow.camera,{left:-1.5,right:1.5,bottom:-1.5,top:1.5,near:.1,far:7});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.mapSize.set(1024,1024);
  key.shadow.normalBias=.002;
  key.shadow.bias=-.00015;
  scene.add(fill,key,key.target);
  const objects=[];
  const background=new T.Color(0x252b30);
  const black=new T.MeshBasicMaterial({color:0}), white=new T.MeshBasicMaterial({color:0xffffff});
  for (const item of spec.meshes) {
    const material=new T.MeshStandardMaterial({roughness:.58,metalness:.04});
    if (item.color) material.color.setRGB(...item.color,T.SRGBColorSpace);
    if (item.texture) {
      material.map=await new T.TextureLoader().loadAsync(item.texture);
      material.map.flipY=false;
      material.map.wrapS=material.map.wrapT=T.RepeatWrapping;
      material.map.colorSpace=T.SRGBColorSpace;
    }
    const mesh=new T.Mesh(await meshGeometry(item,binary),material);
    mesh.castShadow=item.role!=='floor';
    mesh.receiveShadow=true;
    objects.push({mesh,role:item.role,material});
    scene.add(mesh);
  }

  function appearance(seed) {
    const style=recipe(spec.asset,seed);
    fill.intensity=style.fill;
    key.intensity=style.key;
    key.color.set(style.lampColor);
    key.position.set(...style.lamp);
    for (const {role,material} of objects) {
      if (role==='table'||role==='floor') {
        material.color.set(style[role]);
        material.roughness=role==='floor'?.92:style.roughness;
        material.map?.dispose();
        material.map=surface(style,role==='floor');
        material.needsUpdate=true;
      } else if (role==='target') {
        material.color.set(style.paint);
        material.roughness=style.gloss;
      }
    }
    return style;
  }
  const rgba=new Uint8Array(width*height*4);
  function render(index,masks,output) {
    const start=index*(objects.length+1)*12;
    objects.forEach(({mesh},j)=>applyTransform(mesh,tracks,start+j*12));
    applyTransform(camera,tracks,start+objects.length*12);
    scene.background=background;
    renderer.render(scene,camera);
    if (output) {
      // WebGL readback is bottom-up RGBA. The dataset uses top-down RGB24.
      gl.readPixels(0,0,width,height,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
      if (gl.isContextLost() || gl.getError() !== gl.NO_ERROR) throw Error('RGB readback failed');
      let dst=0;
      for (let y=height-1; y>=0; --y) {
        const stop=(y+1)*width*4;
        for (let i=y*width*4; i<stop; i+=4) {
          output[dst++]=rgba[i];
          output[dst++]=rgba[i+1];
          output[dst++]=rgba[i+2];
        }
      }
      return;
    }
    const result={rgb:renderer.domElement.toDataURL('image/png')};
    if (masks) {
      scene.background=black.color;
      for (const {mesh,role} of objects) mesh.material=role==='target'?white:black;
      renderer.shadowMap.autoUpdate=false;
      renderer.render(scene,camera);
      result.mask=renderer.domElement.toDataURL('image/png');
      renderer.shadowMap.autoUpdate=true;
      for (const {mesh,material} of objects) mesh.material=material;
    }
    return result;
  }
  function batch(indices) {
    const stride=width*height*3;
    const data=new Uint8Array(stride*indices.length);
    indices.forEach((index,i)=>render(index,false,data.subarray(i*stride,(i+1)*stride)));
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([data]));
    a.download='rgb.bin';
    a.click();
    return a.href;
  }
  return {env,appearance,render,batch};
}
