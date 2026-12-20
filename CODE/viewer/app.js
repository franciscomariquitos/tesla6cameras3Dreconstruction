// Adapted from FaceNinja viewer3d.html, Copyright 2026 FaceNinja, Apache-2.0.
// Changes: offline dependencies, photographic road, Gaussian walls, PTS and telemetry,
// front-origin rig, camera modes, local overlays and controls.
import * as T from "three";
import {configure, selectInitial, place, inspection, splats, setupHybrid} from "./scene.js";
import {overlays} from "./overlays.js";
import {OrbitControls} from "three/addons/controls/OrbitControls.js";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {KTX2Loader} from "three/addons/loaders/KTX2Loader.js";
import {MeshoptDecoder} from "three/addons/libs/meshopt_decoder.module.js";

const el = id => document.getElementById(id);
const state = window.reality = {ready:false, playing:false, mode:"chase", errors:[]};
const V = T.Vector3, up = new V(0,1,0);
const scene = new T.Scene(), camera = new T.PerspectiveCamera(54,1,.08,220);
const controls = new OrbitControls(camera,el("view"));
// O grupo world recebe os dados métricos com Z para cima. Fazemos a mudança de eixos
// uma vez no grupo, para que veículos, nuvem e câmaras mantenham o mesmo referencial.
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
let inspectVisible=false;
let updateObjects=()=>{};
const target = new V(), direction = new V(), vehicle = new T.Group();
world.add(vehicle);
const layers = {};
// A mesma fotografia pode aparecer no mosaico e na comparação. Guardamos a promessa
// de descodificação para que ambos reutilizem o mesmo pedido ainda em curso.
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
  node.dataset.path=path;
  node.dataset.seq=String(seq);
  node.style.visibility="hidden";
  photograph(path).then(image=>{
    // Se o utilizador arrastou a barra de tempo, uma resposta atrasada já pode
    // pertencer a outra câmara ou a outro instante.
    if(node.dataset.path!==path||node.dataset.seq!==String(seq))return;
    node.src=image.src;
    node.style.visibility="visible";
  }).catch(fail);
}
let calibrated,inspect,spark,cameras,hybrid,routeInfo;
let fpsTime=0,rendered=0;
const held=new Set();
// Vários controlos podem mudar no mesmo instante. Basta marcar a cena para
// a desenhar uma única vez no próximo ciclo de animação.
const refresh=()=>{dirty=true;};
const fog=scene.fog;
function compare(){
  const frame=frames[lastIndex];
  const photo=el("rectified");
  const view=frame.views?.[state.camera]??frame;
  photo.hidden=!state.calibrated;
  if(photo.dataset.camera!==state.camera){
    photo.dataset.camera=state.camera;
    photo.dataset.seq="";
  }
  if(view.rectified&&photo.dataset.seq!==String(frame.frame_seq_no)){
    displayPhoto(photo,view.rectified,frame.frame_seq_no);
    for(let b=lastIndex+1;b<Math.min(lastIndex+4,frames.length);b++){
      const path=inspect?frames[b].views[state.camera]?.rectified:frames[b].rectified;
      if(path)photograph(path).catch(fail);
    }
  }
  // A fotografia preenche a janela e perde as margens que ficam de fora. A projeção
  // 3D precisa do mesmo recorte. O meio píxel passa do centro do píxel à sua aresta,
  // mantendo o ponto principal onde a calibração o colocou.
  const {K,size:[w,h],T_ego_cam}=cameras?.[state.camera]??calibrated;
  const scale=Math.max(innerWidth/w,innerHeight/h);
  const cx=(K[0][2]+.5-w/2)*scale+innerWidth/2;
  const cy=(K[1][2]+.5-h/2)*scale+innerHeight/2;
  const dx=camera.near/(K[0][0]*scale),dy=camera.near/(K[1][1]*scale);
  camera.projectionMatrix.makePerspective(-cx*dx,(innerWidth-cx)*dx,cy*dy,-(innerHeight-cy)*dy,camera.near,camera.far);
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  // Lendo da direita para a esquerda, passamos dos eixos da câmara gráfica para
  // os do OpenCV, da câmara para o carro, do carro para o mundo e daí para o Three.js.
  const matrix=new T.Matrix4().makeRotationX(-Math.PI/2)
    .multiply(new T.Matrix4().set(...frame.T_we))
    .multiply(new T.Matrix4().set(...T_ego_cam))
    .multiply(new T.Matrix4().makeScale(1,-1,-1));
  matrix.decompose(camera.position,camera.quaternion,camera.scale);
  state.optical=matrix.clone().multiply(new T.Matrix4().makeScale(1,-1,-1)).elements;
  state.projection=camera.projectionMatrix.elements.slice();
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
async function model(name,colour){
  const g=(await loader.loadAsync(name+".glb")).scene;
  // Os modelos do trânsito têm Y para cima e a frente em +Z. Rodamos a carroçaria
  // para +X e usamos o centro da base como ponto de apoio na estrada.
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
      // O Juniper da Tesla Studio aponta para −Z. Por isso usa uma rotação diferente
      // da aplicada aos restantes veículos.
      juniper.applyMatrix4(new T.Matrix4().makeBasis(new V(0,-1,0),new V(0,0,1),new V(-1,0,0)));
      const bounds=new T.Box3().setFromObject(juniper,true);
      const length=bounds.max.x-bounds.min.x;
      if(!Number.isFinite(length)||length<=0)throw Error("Invalid Juniper dimensions");
      // Ajustamos apenas o modelo visual ao comprimento de 4,794 m. A escala da rua
      // e a posição das câmaras continuam a ser as da reconstrução.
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
  // Os instantes das poses não são equidistantes. Procuramos o par que contém o
  // tempo pedido e calculamos a fração do intervalo em segundos.
  let lo=0, hi=frames.length-1;
  while(hi-lo>1){
    const mid=(lo+hi)>>1;
    if(frames[mid].t<=time)lo=mid;
    else hi=mid;
  }
  return [lo,(time-frames[lo].t)/(frames[hi].t-frames[lo].t)];
}
function pose(time){
  // A posição e a orientação variam continuamente entre duas poses. Já a imagem
  // e o identificador SEI têm de pertencer a um fotograma real, o mais próximo.
  const [i,a]=segment(time), j=i+1, k=a<.5?i:j;
  const f=frames[i], g=frames[j];
  vehicle.position.lerpVectors(f.p,g.p,a);
  vehicle.position.z=T.MathUtils.lerp(f.ground,g.ground,a);
  vehicle.quaternion.slerpQuaternions(f.q,g.q,a);
  {
    state.arc=T.MathUtils.lerp(f.arc,g.arc,a);
    state.contact=f.contact&&g.contact;
    // Mantemos a direção do veículo em planta e inclinamos os eixos longitudinal
    // e transversal segundo o declive da estrada. O produto externo dá a normal local.
    const [s,r]=f.slope.map((v,i)=>T.MathUtils.lerp(v,g.slope[i],a));
    const x=new V(1,0,0).applyQuaternion(vehicle.quaternion).setZ(0).normalize();
    const y=new V(-x.y,x.x,0);
    x.z=s;y.z=r;x.normalize();
    const z=new V().crossVectors(x,y).normalize();
    vehicle.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x,y.crossVectors(z,x),z));
  }
  const forward=new V(1,0,0).applyQuaternion(vehicle.quaternion);
  direction.set(forward.x,0,-forward.y).normalize();
  const p=vehicle.position;
  target.set(p.x,p.z,-p.y);
  if(k!==lastIndex){
    lastIndex=k;
    const r=frames[k];
    el("speed").textContent=(r.speed_mps*3.6).toFixed(1);
    state.seq=r.frame_seq_no;
  }
  if(inspect){
    // Ao ocultar as câmaras ainda fazemos uma atualização para retirar da janela
    // as imagens e os eixos anteriores. Depois evitamos carregar fotografias invisíveis.
    const show=!state.gaussianMap?.street||el("all").checked||el("axes").checked||
      state.mode==="compare"||(!document.body.classList.contains("immersive")&&
        (el("photo").checked||el("mapOptions")?.getAttribute("aria-expanded")==="true"));
    if(show||inspectVisible)inspect(frames[k]);
    inspectVisible=show;
  }
  // Na comparação, o trânsito tem de corresponder à fotografia que está no ecrã.
  // Nas vistas livres usamos o tempo contínuo para evitar saltos entre fotografias.
  updateObjects(state.mode==="compare"?frames[k].t:time);
  el("time").textContent=time.toFixed(2)+" s";
  el("timeline").value=time;
  state.time=time;
}
function placeCamera(reset=false){
  const mode=state.mode;
  controls.enablePan=mode==="free"||mode==="map";
  controls.enabled=controls.enablePan||mode==="orbit";
  if(mode==="tour"){
    // O passeio tem uma trajetória virtual própria. A barra indica o progresso
    // ao longo desse percurso, sem impor a posição real das câmaras do Tesla.
    const path=state.gaussianMap.tour;
    const u=T.MathUtils.clamp((t-start)/(end-start),0,1)*(path.length-1);
    const i=Math.min(Math.floor(u),path.length-2);
    const ray=path[i].map((x,j)=>T.MathUtils.lerp(x,path[i+1][j],u-i));
    camera.position.fromArray(ray);
    controls.target.fromArray(ray,3).multiplyScalar(5).add(camera.position);
    controls.update();
    return;
  }
  if(mode==="map"){
    if(reset){
      // Enquadramos os limites da rua pelas duas dimensões da janela. O centro
      // em coordenadas do mundo (X, Y, Z) passa a (X, Z, −Y) no Three.js.
      const [a,b]=state.gaussianMap.bounds.map(p=>new V(...p));
      const size=b.clone().sub(a).multiplyScalar(.5);
      const c=a.lerp(b,.5);
      const half=Math.tan(T.MathUtils.degToRad(camera.fov*.5));
      const distance=.6*size.y+.8*size.z+Math.max(
        size.x/(.97*half*camera.aspect),(.8*size.y+.6*size.z)/(.68*half));
      controls.target.set(c.x,c.z,-c.y);
      camera.position.copy(controls.target).addScaledVector(new V(0,.8,.6),distance);
      controls.update();
    }
    return;
  }
  if(mode==="compare"){compare();return;}
  if(place({mode,reset,routeInfo,frames,camera,controls,target,direction,state}))return;
  if(mode==="chase"||mode==="top"||reset){
    const top=mode==="top";
    const side=mode==="orbit"||mode==="free";
    camera.position.copy(target).addScaledVector(direction,top?-.02:side?-6:-Number(el("distance").value));
    camera.position.y+=top?17:side?6:Number(el("height").value);
    if(side){
      camera.position.addScaledVector(new V().crossVectors(direction,up),5);
      if(state.gaussianMap){
        camera.position.addScaledVector(direction,-10);
        camera.position.addScaledVector(new V().crossVectors(direction,up),4);
        camera.position.y+=9;
      }
    }
    controls.target.copy(target).addScaledVector(direction,side?0:top?1:2.9);
    controls.target.y+=top?0:.45;
    if(mode==="chase")controls.target.y=camera.position.y+
      (Number(el("distance").value)+2.9)*Math.tan(T.MathUtils.degToRad(Number(el("pitch").value)));
    controls.update();
  }else if(mode==="orbit"){
    // Ao seguir o veículo em órbita, deslocamos a câmara e o alvo pelo mesmo vetor.
    // Assim o utilizador conserva o ângulo e a distância que escolheu.
    camera.position.add(target.clone().sub(controls.target));
    controls.target.copy(target);
    controls.update();
  }
}
function mode(name){
  // Ao passar de Passeio para Livre queremos ficar exatamente no ponto do voo
  // em que o utilizador pediu o controlo.
  const takeover=state.mode==="tour"&&name==="free";
  if(takeover)setPlaying(false);
  state.mode=name;
  const comparing=name==="compare";
  vehicle.visible=!comparing;
  el("comparison").hidden=!comparing;
  // A vista geral ultrapassa os 83 m da neblina usada na condução.
  scene.fog=comparing||name==="map"||name==="tour"?null:fog;
  for(const [key,group] of Object.entries(layers)){
    group.visible=el(key).checked&&(!comparing||key==="objects");
  }
  camera.updateProjectionMatrix();
  document.querySelectorAll("[data-mode]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===name));
  placeCamera(!takeover);
  dirty=true;
}
function setPlaying(value){
  if(value&&state.mode==="tour"&&t>=end)t=start;
  state.playing=value;
  fpsTime=performance.now();rendered=0;
  if(!value)el("fps").textContent="Pausa";
  prev=performance.now();
  el("play").textContent=value?"Ⅱ":"▶";
  el("play").setAttribute("aria-label",value?"Pause":"Play");
}
function animate(now){
  if(state.playing){
    // Usamos o intervalo real entre desenhos. Se a GPU demorar mais num fotograma,
    // o relógio do percurso continua a avançar à velocidade selecionada.
    t+=Math.max(0,now-prev)/1000*Number(el("rate").value);
    if(t>end&&state.mode==="tour"){
      t=end;
      setPlaying(false);
    }
    if(t>end)t=start+(t-start)%(end-start);
    dirty=true;
  }
  if((state.mode==="free"||state.mode==="map")&&held.size){
    // Limitamos o passo depois de uma pausa do navegador. Sem esse limite, deixar
    // uma tecla premida ao mudar de janela poderia atirar a câmara para fora da rua.
    const step=Math.min(.1,(now-prev)/1000)*(held.has("ShiftLeft")?18:5);
    const axis=(a,b)=>Number(held.has(a))-Number(held.has(b));
    const delta=new V(axis("KeyD","KeyA"),axis("KeyE","KeyQ"),axis("KeyS","KeyW"))
      .applyQuaternion(camera.quaternion).multiplyScalar(step);
    camera.position.add(delta);
    controls.target.add(delta);
    dirty=true;
  }
  prev=now;
  // Com a reprodução parada e sem alterações, a última imagem continua válida.
  // A grelha das seis câmaras também dispensa o desenho da cena 3D.
  if(dirty){
    dirty=false;
    pose(t);
    placeCamera();
    if(!el("all").checked){
      scene.background.setHex(state.cloud?0x26394b:0x000000);
      vehicle.visible=state.mode!=="compare"&&el("showEgo").checked;
      hybrid(camera);
      const map=state.gaussianMap;
      if(map?.background&&spark.visible&&["gs","photoStreet"].includes(state.composition)&&map.models.includes(state.variant)){
        scene.background.setRGB(...map.background,T.SRGBColorSpace);
      }
      renderer.render(scene,camera);
      if(state.gaussianMap){
        state.observer=camera.matrixWorld.toArray();
        state.projection=camera.projectionMatrix.toArray();
      }
      state.memory={...renderer.info.memory};
      state.draws=(state.draws||0)+1;
      if(spark){
        state.active=spark.activeSplats;
        state.sorting=spark.visible&&spark.sorting;
        rendered++;
        if(now-fpsTime>1000){
          state.fps=1000*rendered/(now-fpsTime);
          if(state.playing)el("fps").textContent=state.fps.toFixed(1)+" fps";
          fpsTime=now;rendered=0;
        }
      }
    }
  }
  requestAnimationFrame(animate);
}
async function boot(){
  const tl=await (await fetchLocal("full/timeline.json")).json();
  configure(refresh);
  routeInfo=tl.native;
  camera.far=800;
  const params=new URLSearchParams(location.search);
  const modelKey=params.get("model")??tl.gaussianMap.models[0];
  if(!Object.hasOwn(tl.gaussians,modelKey))throw Error("Modelo indisponível neste percurso");
  tl.hybrid.default=modelKey;
  state.gaussianMap=tl.gaussianMap;
  if(tl.gaussianMap.bounds){
    const map=document.createElement("button");
    map.dataset.mode="map";
    map.textContent="Mapa";
    map.title="Enquadrar toda a rua";
    document.querySelector('[data-mode="free"]').after(map);
    if(tl.gaussianMap.tour){
      const tour=document.createElement("button");
      tour.dataset.mode="tour";
      tour.textContent="Passeio";
      tour.title="Voo virtual · use a barra de tempo e passe a Livre para explorar";
      map.after(tour);
      if(params.get("view")==="tour"&&!params.has("t"))tl.gaussianMap.time=tl.frames[0].t;
    }
  }
  document.body.classList.add("gaussian-map");
  el("layers").open=false;
  el("photo").checked=false;
  renderer=new T.WebGLRenderer({canvas:el("view"),antialias:!tl.gaussians,powerPreference:"high-performance"});
  // Um ecrã de alta densidade multiplica o número de píxeis a desenhar. Limitamos
  // esse custo sem mexer na calibração usada no modo de comparação.
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));
  resize();
  window.addEventListener("resize",resize);
  controls.addEventListener("change",()=>{dirty=true;});
  const ktx=new KTX2Loader().setTranscoderPath("./addons/libs/basis/").detectSupport(renderer);
  loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx);
  frames=tl.frames;
  calibrated=tl.front_camera;
  document.querySelector('[data-mode="compare"]').hidden=!calibrated;
  el("wipe").oninput=e=>el("comparison").style.setProperty("--split",e.target.value+"%");
  // Decompomos cada pose uma vez para interpolar translações e rotações separadamente.
  for(const f of frames){
    f.p=new V(); f.q=new T.Quaternion();
    new T.Matrix4().set(...f.T_we).decompose(f.p,f.q,new V());
  }
  start=frames[0].t; end=frames.at(-1).t;
  t=T.MathUtils.clamp(Number(new URLSearchParams(location.search).get("t")??tl.gaussianMap?.time??tl.trafficStart??(start+.25*(end-start))),start,end);
  el("title").textContent=tl.title;
  el("capture").textContent=tl.clip.replace("_","  ·  ");
  el("source").textContent=tl.provenance;
  el("end").textContent=end.toFixed(2)+" s";
  Object.assign(el("timeline"),{min:start,max:end,value:t});
  if(innerWidth<800)el("layers").open=false;
  layer("route",path());
  el("status").textContent="Loading street and vehicle…";
  // Os três carregamentos usam o mesmo referencial, mas nenhum depende da
  // descodificação dos outros dois.
  const [car,wallMap,traffic]=await Promise.all([
    egoModel(tl),
    splats({tl,scene,world,renderer,state,refresh,fail}),
    overlays({tl,layer,model,fetchLocal,el})
  ]);
  ego=car;
  spark=wallMap;
  updateObjects=traffic;
  ego.position.x=-.8; // illustrative front-camera lever arm
  vehicle.add(ego);
  const shadow=new T.Mesh(new T.PlaneGeometry(5.5,2.7),new T.ShaderMaterial({
    transparent:true,depthWrite:false,
    vertexShader:"varying vec2 coord;void main(){coord=uv*2.-1.;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}",
    fragmentShader:"varying vec2 coord;void main(){float d=length(pow(abs(coord),vec2(3.)));gl_FragColor=vec4(.01,.02,.03,.68*(1.-smoothstep(.15,1.,d)));}"
  }));
  shadow.position.set(ego.position.x,0,.065);
  vehicle.add(shadow);
  layer("points",new T.Group());
  cameras=tl.cameras;
  const beforeRig=world.children.length;
  inspect=inspection(tl,world,state,refresh,mode);
  // Só mostramos os volumes de visão das câmaras quando a camada é pedida.
  for(const helper of world.children.slice(beforeRig))helper.visible=false;
  state.camera=el("camera").value;
  camera.near=.01;
  hybrid=await setupHybrid(tl,spark,scene,layers,refresh,state,fail);

  el("photo").onchange=()=>{el("cameraTile").hidden=!el("photo").checked;refresh();};
  el("nextPose").onclick=()=>{
    setPlaying(false);
    t=(frames.find(f=>f.knot&&f.t>t+.00001)??frames.find(f=>f.knot)).t;
    refresh();
  };
  selectInitial();
  if(tl.traffic){
    const params=new URLSearchParams(location.search);
    const controls=el("objects").parentElement;
    controls.insertAdjacentHTML("afterend",'<div id="trafficNav"><button id="restartStreet">Início</button><button id="nextTraffic">Ver trânsito ›</button></div>');
    const jump=time=>{
      setPlaying(false);
      el("all").checked=false;
      if(tl.perception)el("perception").checked=true;
      el("objects").checked=true;
      el("objects").dispatchEvent(new Event("change"));
      t=time;
      mode("chase");
      refresh();
    };
    el("restartStreet").onclick=()=>jump(start);
    const times=tl.trafficTimes||[];
    el("nextTraffic").disabled=!times.length;
    el("nextTraffic").onclick=()=>jump(times.find(time=>time>t+.1)??times[0]);
    if(params.has("grid"))el("all").checked=true;
  }
  pose(t);
  const view=new URLSearchParams(location.search).get("view");
  // O passeio pode atravessar o espaço ocupado pelo Tesla. Começamos com a rua
  // estática e deixamos o utilizador ligar de novo o carro e o trânsito.
  if(view==="tour"&&tl.gaussianMap.tour){
    el("showEgo").checked=false;
    if(tl.perception)el("perception").checked=false;
  }
  mode([...document.querySelectorAll("[data-mode]")].some(b=>b.dataset.mode===view)?view:"orbit");
  ktx.dispose();
  document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>mode(b.dataset.mode));
  el("play").disabled=false;
  el("play").onclick=()=>setPlaying(!state.playing);
  el("timeline").oninput=e=>{setPlaying(false);t=Number(e.target.value);dirty=true;};
  for(const id of ["pitch","height","distance"]){
    const show=()=>{
      el(id).nextElementSibling.textContent=el(id).value+(id==="pitch"?"°":" m");
      refresh();
    };
    el(id).oninput=show;
    show();
  }
  el("view").title=
    "Órbita · Arraste e use a roda. Livre · WASD, Q/E e Shift. Ocultar · H. Mostrar · Esc";
  window.addEventListener("keyup",e=>held.delete(e.code));
  window.addEventListener("blur",()=>held.clear());
  window.addEventListener("keydown",e=>{
    if(e.ctrlKey||e.metaKey||e.altKey)return;
    if(e.code==="KeyH"&&!e.repeat){
      el("all").checked=false;
      document.body.classList.toggle("immersive");
      refresh();
    }
    if(e.code==="Escape"){document.body.classList.remove("immersive");refresh();}
    if(["KeyW","KeyS","KeyA","KeyD","KeyQ","KeyE","ShiftLeft"].includes(e.code))held.add(e.code);
    if(e.code==="Space"&&!["BUTTON","SELECT","INPUT","SUMMARY"].includes(e.target.tagName)){
      e.preventDefault();setPlaying(!state.playing);
    }
  });
  animate(performance.now());
  el("status").hidden=true;
  state.ready=true;
}
boot().catch(fail);
