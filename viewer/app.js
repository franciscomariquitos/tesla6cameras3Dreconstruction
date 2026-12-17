// Adapted from FaceNinja viewer3d.html, Copyright 2026 FaceNinja, Apache-2.0.
// Changes: offline dependencies, GLB environment, raw SPZ points, PTS and telemetry,
// front-origin rig, camera modes, local overlays and controls.
import * as T from "three";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {KTX2Loader} from "three/addons/loaders/KTX2Loader.js";
import {MeshoptDecoder} from "three/addons/libs/meshopt_decoder.module.js";

const el = id => document.getElementById(id);
const state = window.reality = {ready:false, playing:false, mode:"chase", errors:[]};
const V = T.Vector3, up = new V(0,1,0);
const scene = new T.Scene(), camera = new T.PerspectiveCamera(54,1,.08,220);
const controls = new OrbitControls(camera,el("view"));
const world = new T.Group();
world.rotation.x = -Math.PI/2; // (east, north, up) -> (east, up, -north)
scene.add(world);
scene.background = new T.Color(0x26394b);
scene.fog = new T.Fog(0x415767,27,83);
scene.add(new T.HemisphereLight(0xffffff,0x8292ae,1.8));
const sun = new T.DirectionalLight(0xfff6dc,2.15);
sun.position.set(6,14,3);
scene.add(sun);
let renderer, loader, frames, t, start, end, ego, lastIndex=-1, prev, dirty=true;
let updateObjects=()=>{};
const target = new V(), direction = new V(), vehicle = new T.Group();
world.add(vehicle);
const layers = {};
// Keep a small window of decoded frames. Fast playback may skip images, so never
// replace the current frame with a late response from an earlier seek.
const photos=new Map();
function photograph(path){
  if(!photos.has(path)){
    const image=new Image();
    image.src="./scene/"+path;
    photos.set(path,image.decode().then(()=>image));
    if(photos.size>12)photos.delete(photos.keys().next().value);
  }
  return photos.get(path);
}
function displayPhoto(node,path,seq){
  node.dataset.seq=String(seq);
  node.style.visibility="hidden";
  photograph(path).then(image=>{
    if(node.dataset.seq!==String(seq))return;
    node.src=image.src;
    node.style.visibility="visible";
  }).catch(fail);
}
let calibrated;
const fog=scene.fog;
function compare(){
  const frame=frames[lastIndex];
  const photo=el("rectified");
  if(photo.dataset.seq!==String(frame.frame_seq_no)){
    displayPhoto(photo,frame.rectified,frame.frame_seq_no);
    for(let b=lastIndex+1;b<Math.min(lastIndex+4,frames.length);b++)photograph(frames[b].rectified).catch(fail);
  }
  // Match object-fit:cover exactly, including the off-centre OpenCV principal point.
  const {K,size:[w,h],T_ego_cam}=calibrated;
  const scale=Math.max(innerWidth/w,innerHeight/h);
  const cx=(K[0][2]+.5-w/2)*scale+innerWidth/2;
  const cy=(K[1][2]+.5-h/2)*scale+innerHeight/2;
  const dx=camera.near/(K[0][0]*scale),dy=camera.near/(K[1][1]*scale);
  camera.projectionMatrix.makePerspective(-cx*dx,(innerWidth-cx)*dx,cy*dy,-(innerHeight-cy)*dy,camera.near,camera.far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  // Local OpenGL camera axes to OpenCV, then to the rig, world, and Three.js.
  const matrix=new T.Matrix4().makeRotationX(-Math.PI/2)
    .multiply(new T.Matrix4().set(...frame.T_we))
    .multiply(new T.Matrix4().set(...T_ego_cam))
    .multiply(new T.Matrix4().makeScale(1,-1,-1));
  matrix.decompose(camera.position,camera.quaternion,camera.scale);
}
function fail(e){
  console.error(e);
  state.errors.push(String(e));
  el("status").hidden=false;
  el("status").textContent=String(e);
}
async function fetchLocal(name){
  const res=await fetch("./scene/"+name);
  if(!res.ok) throw Error(name+" · HTTP "+res.status);
  return res;
}
function layer(name, group, parent=world){
  layers[name]=group;
  parent.add(group);
  const input=el(name);
  input.disabled=false;
  group.visible=input.checked;
  input.onchange=()=>{group.visible=input.checked;dirty=true;};
}
function resize(){
  camera.aspect=innerWidth/innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth,innerHeight,false);
  dirty=true;
}
// Decode the v2 degree-zero layout written by tools/export_web3d.py.
// Display as simple RGB points. There is no trained radiance field.
async function points(name,sigma){
  const data = (await fetchLocal(name)).body.pipeThrough(new DecompressionStream("gzip"));
  const bytes=new Uint8Array(await new Response(data).arrayBuffer());
  const h=new DataView(bytes.buffer), n=h.getUint32(8,true), unit=2**(-bytes[13]);
  if(h.getUint32(0,true)!==0x5053474e || h.getUint32(4,true)!==2 || bytes[12]!==0 ||
     bytes.length!==16+n*19) throw Error("Unsupported SPZ");
  const xyz=new Float32Array(3*n), rgb=new Float32Array(3*n);
  for(let i=0;i<xyz.length;i++){
    xyz[i]=(h.getInt32(16+3*i,true)<<8>>8)*unit;
    const c=T.MathUtils.clamp((bytes[16+10*n+i]/255-.5)*.28209479/.15+.5,0,1);
    rgb[i]=c<=.04045?c/12.92:((c+.055)/1.055)**2.4;
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute("position",new T.BufferAttribute(xyz,3));
  geo.setAttribute("color",new T.BufferAttribute(rgb,3));
  state.samples=n;
  return new T.Points(geo,new T.PointsMaterial({vertexColors:true,size:sigma*2}));
}
async function model(name,colour){
  const g=(await loader.loadAsync(name+".glb")).scene;
  // CC0 traffic models are Y-up facing +Z. Normalize to ground contact, +X forward.
  g.applyMatrix4(new T.Matrix4().makeBasis(new V(0,0,1),new V(1,0,0),new V(0,1,0)).transpose());
  const box=new T.Box3().setFromObject(g,true), c=box.getCenter(new V());
  g.position.sub(new V(c.x,c.y,box.min.z));
  g.traverse(m=>{
    if(!m.isMesh)return;
    const old=m.material;
    const paint=old.name.startsWith("paint_body");
    m.material=new T.MeshStandardMaterial({color:paint?colour:old.color,map:paint?null:old.map,
      roughness:.5,metalness:.1,side:T.DoubleSide});
  });
  const result=new T.Group();
  result.add(g);
  return result;
}
async function egoModel(timeline){
  if(timeline.ego_model){
    try{
      const juniper=(await loader.loadAsync("./scene/"+timeline.ego_model)).scene;
      // Studio GLB is +Y up, -Z forward. Convert to ego forward, left, up.
      juniper.applyMatrix4(new T.Matrix4().makeBasis(new V(0,-1,0),new V(0,0,1),new V(-1,0,0)));
      const bounds=new T.Box3().setFromObject(juniper,true);
      const length=bounds.max.x-bounds.min.x;
      if(!Number.isFinite(length)||length<=0)throw Error("Invalid Juniper dimensions");
      juniper.scale.multiplyScalar(4.794/length);
      bounds.setFromObject(juniper,true);
      const centre=bounds.getCenter(new V());
      juniper.position.sub(new V(centre.x,centre.y,bounds.min.z));
      juniper.traverse(node=>{
        if(!node.isMesh)return;
        for(const material of [node.material].flat()){
          if(material.name==="exterior_paint")material.color.setHex(0xf2f3f5);
        }
      });
      const group=new T.Group();
      group.add(juniper);
      state.egoModel="juniper";
      el("ego-credit").hidden=false;
      return group;
    }catch(error){
      console.warn("Juniper unavailable, using the generic ego vehicle",error);
    }
  }
  state.egoModel="generic";
  return model("suv",0xe7f4ff);
}
function path(){
  const p=frames.map(f=>new V(f.p.x,f.p.y,f.ground+.075));
  return new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(p),p.length*2,.045,6,false),
    new T.MeshBasicMaterial({color:0x50f9e3}));
}
function segment(time){
  let lo=0, hi=frames.length-1;
  while(hi-lo>1){
    const mid=(lo+hi)>>1;
    if(frames[mid].t<=time)lo=mid;
    else hi=mid;
  }
  return [lo,(time-frames[lo].t)/(frames[hi].t-frames[lo].t)];
}
function pose(time){
  const [i,a]=segment(time), j=i+1, k=a<.5?i:j;
  const f=frames[i], g=frames[j];
  vehicle.position.lerpVectors(f.p,g.p,a);
  vehicle.position.z=T.MathUtils.lerp(f.ground,g.ground,a)+.035;
  vehicle.quaternion.slerpQuaternions(f.q,g.q,a);
  const forward=new V(1,0,0).applyQuaternion(vehicle.quaternion);
  direction.set(forward.x,0,-forward.y).normalize();
  const p=vehicle.position;
  target.set(p.x,p.z,-p.y);
  if(k!==lastIndex){
    lastIndex=k;
    const r=frames[k];
    displayPhoto(el("front"),r.front,r.frame_seq_no);
    el("seq").textContent="SEI "+r.frame_seq_no;
    for(let b=k+1;b<Math.min(k+4,frames.length);b++) photograph(frames[b].front).catch(fail);
    el("speed").textContent=(r.speed_mps*3.6).toFixed(1);
    state.seq=r.frame_seq_no;
  }
  updateObjects(time);
  el("time").textContent=time.toFixed(2)+" s";
  el("timeline").value=time;
  state.time=time;
}
function placeCamera(reset=false){
  const mode=state.mode;
  controls.enabled=mode==="free"||mode==="orbit";
  controls.enablePan=mode==="free";
  if(mode==="compare"){compare();return;}
  if(mode==="chase"||mode==="top"||reset){
    const top=mode==="top";
    const side=mode==="orbit"||mode==="free";
    camera.position.copy(target).addScaledVector(direction,top?-.02:side?-6:-8.6);
    camera.position.y+=top?17:side?6:4.4;
    if(side)camera.position.addScaledVector(new V().crossVectors(direction,up),5);
    controls.target.copy(target).addScaledVector(direction,side?0:top?1:2.9);
    controls.target.y+=top?0:.45;
    controls.update();
  }else if(mode==="orbit"){
    camera.position.add(target.clone().sub(controls.target));
    controls.target.copy(target);
    controls.update();
  }
}
function mode(name){
  state.mode=name;
  const comparing=name==="compare";
  vehicle.visible=!comparing;
  el("comparison").hidden=!comparing;
  scene.fog=comparing?null:fog;
  for(const [key,group] of Object.entries(layers))group.visible=comparing?key==="mesh":el(key).checked;
  camera.updateProjectionMatrix();
  document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===name));
  placeCamera(true);
  dirty=true;
}
function setPlaying(value){
  state.playing=value;
  prev=performance.now();
  el("play").textContent=value?"Ⅱ":"▶";
  el("play").setAttribute("aria-label",value?"Pause":"Play");
}
function animate(now){
  if(state.playing){
    t+=Math.max(0,now-prev)/1000*Number(el("rate").value);
    if(t>end)t=start+(t-start)%(end-start);
    dirty=true;
  }
  prev=now;
  if(dirty){
    dirty=false;
    pose(t);
    placeCamera();
    renderer.render(scene,camera);
  }
  requestAnimationFrame(animate);
}
async function boot(){
  renderer=new T.WebGLRenderer({canvas:el("view"),antialias:true,powerPreference:"high-performance"});
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
  resize();
  window.addEventListener("resize",resize);
  controls.addEventListener("change",()=>{dirty=true;});
  const ktx=new KTX2Loader().setTranscoderPath("./addons/libs/basis/").detectSupport(renderer);
  loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx);
  const tl=await (await fetchLocal("timeline.json")).json();
  frames=tl.frames;
  calibrated=tl.front_camera;
  document.querySelector('[data-mode="compare"]').hidden=!calibrated||!tl.mesh;
  el("wipe").oninput=e=>el("comparison").style.setProperty("--split",e.target.value+"%");
  for(const f of frames){
    f.p=new V(); f.q=new T.Quaternion();
    new T.Matrix4().set(...f.T_we).decompose(f.p,f.q,new V());
  }
  start=frames[0].t; end=frames.at(-1).t;
  t=T.MathUtils.clamp(Number(new URLSearchParams(location.search).get("t")??(start+.25*(end-start))),start,end);
  el("title").textContent=tl.title;
  el("capture").textContent=tl.clip.replace("_","  ·  ");
  el("source").textContent=tl.provenance;
  el("end").textContent=end.toFixed(2)+" s";
  Object.assign(el("timeline"),{min:start,max:end,value:t});
  el("photo").onchange=()=>{el("inset").hidden=!el("photo").checked;};
  el("front").onclick=()=>el("inset").classList.toggle("large");
  if(innerWidth<800)el("layers").open=false;
  layer("route",path());
  el("status").textContent="Loading street and vehicle…";
  const loaded=await Promise.all([egoModel(tl),points(tl.static,tl.sigma),
    tl.mesh?loader.loadAsync("./scene/"+tl.mesh):null]);
  ego=loaded[0];
  ego.position.x=-.8; // illustrative front-camera lever arm
  vehicle.add(ego);
  const shadow=new T.Mesh(new T.PlaneGeometry(5.5,2.7),new T.ShaderMaterial({
    transparent:true,depthWrite:false,
    vertexShader:"varying vec2 coord;void main(){coord=uv*2.-1.;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
    fragmentShader:"varying vec2 coord;void main(){float d=length(pow(abs(coord),vec2(3.)));gl_FragColor=vec4(.01,.02,.03,.68*(1.-smoothstep(.15,1.,d)));}"
  }));
  shadow.position.set(ego.position.x,0,.065);
  vehicle.add(shadow);
  if(loaded[2])layer("mesh",loaded[2].scene,scene);
  else {el("mesh").checked=false;el("mesh").disabled=true;el("points").checked=true;}
  layer("points",loaded[1]);
  el("points").parentElement.title=tl.point_source+" · untrained";
  if(tl.atlas||tl.semantic){
    const {overlays}=await import("./overlays.js");
    updateObjects=await overlays({tl,layer,model,fetchLocal,el,layers});
  }
  ktx.dispose();
  document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>mode(b.dataset.mode));
  el("play").disabled=false;
  el("play").onclick=()=>setPlaying(!state.playing);
  el("timeline").oninput=e=>{setPlaying(false);t=Number(e.target.value);dirty=true;};
  window.addEventListener("keydown",e=>{
    if(e.code==="Space"&&!["BUTTON","SELECT","INPUT","SUMMARY"].includes(e.target.tagName)){
      e.preventDefault();setPlaying(!state.playing);
    }
  });
  animate(performance.now());
  el("status").hidden=true;
  state.ready=true;
}
boot().catch(fail);
