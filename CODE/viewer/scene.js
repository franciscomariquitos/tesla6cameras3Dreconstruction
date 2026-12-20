// Pessoa 2. Sistema local da Pessoa 1 em metros, com Z para cima.
import * as T from "three";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
const el=id=>document.getElementById(id);
const V=T.Vector3;
const lerp=T.MathUtils.lerp;

export function configure(refresh){
  document.body.classList.add("native");
  document.documentElement.lang="pt-PT";
  for(const id of ["nativeControls","overlay","showEgo","preset","cloud","compositionControls"]){
    (id==="showEgo"?el(id).parentElement:el(id)).hidden=false;
  }
  document.querySelector("summary").textContent="Camadas";
  const names={chase:"Seguir",orbit:"Órbita",top:"Topo",side:"Lateral",free:"Livre",compare:"Comparar"};
  for(const b of document.querySelectorAll("[data-mode]")){
    b.hidden=false;b.textContent=names[b.dataset.mode];
  }
  for(const [id,title] of Object.entries({route:"Trajetória",objects:"Tráfego · sem dados",
     axes:"Câmaras",showEgo:"Juniper",all:"Seis câmaras",exclusion:"Exclusões"})){
    el(id).parentElement.lastChild.textContent=title;
  }
  el("nextPose").textContent="Próximo nó ›";
  el("immersive").textContent="Ocultar · H";
  el("split").firstElementChild.textContent="Fotografia";
  ["Baixa · sem carro","Intermédia","Elevada"].forEach((v,i)=>el("preset").options[i].textContent=v);
  for(const [id,label] of [["height","Altura "],["distance","Atrás "],["pitch","Ângulo "]]){
    el(id).parentElement.firstChild.textContent=label;
  }
  for(const id of ["showEgo","arc","survey"])el(id).onchange=refresh;
  // Cada vista predefinida altera os mesmos controlos que o utilizador ajusta à mão.
  // O evento de entrada mantém o valor apresentado e a posição da câmara de acordo.
  el("preset").onchange=()=>{
    const [distance,height,pitch]=el("preset").value.split(",").map(Number);
    el("showEgo").checked=distance!==3;
    for(const [id,value] of Object.entries({distance,height,pitch})){
      el(id).value=value;el(id).dispatchEvent(new Event("input"));
    }
  };
}

// X,Y,Z (float32) e, por ponto, RGB nativo e estático, densidade, classe e apoio.
async function cloud(tl,state,refresh){
  const cfg=tl.native.cloud,n=cfg.count;
  const buf=await (await fetch("./scene/"+tl.native.route+"/cloud.bin")).arrayBuffer();
  if(buf.byteLength!==n*21)throw Error("Dimensão inválida na nuvem da Pessoa 1");
  // Os primeiros 12 bytes por ponto pertencem ao bloco contínuo de coordenadas.
  // Os nove atributos de cada ponto começam só depois de todos os XYZ.
  const attr=new Uint8Array(buf,12*n),geo=new T.BufferGeometry();
  geo.setAttribute("position",new T.BufferAttribute(new Float32Array(buf,0,n*3),3));
  const color=new T.BufferAttribute(new Float32Array(n*3),3);
  geo.setAttribute("color",color);
  const pts=new T.Points(geo,new T.PointsMaterial({vertexColors:true,size:2.2,sizeAttenuation:false,fog:false}));
  const select=el("cloud");
  if(!cfg.filtered){
    for(const k of ["filtered","dynamic"])select.querySelector('[value="'+k+'"]').disabled=true;
  }
  state.samples=n;
  select.onchange=()=>{
    const key=select.value;
    state.cloud=key;
    if(key){
      const ids=[],c=new T.Color();
      // Alternar entre RGB, densidade e apoio no solo muda as cores e os índices
      // visíveis. As posições continuam a ser as da mesma nuvem registada.
      for(let i=0;i<n;i++){
        const j=9*i,group=attr[j+7],g=attr[j+8];
        if(key==="filtered"&&group!==1)continue;
        if(key==="density")c.setHSL(.65*(1-attr[j+6]/255),.86,.46);
        else if(key==="dynamic")c.setHex([0x475062,0x3ad6ac,0xfb6348,0xf3bd50][group]);
        else if(key==="ground")c.setHex([0x404956,0x7487a5,0x6efcd7][g]);
        else{
          const k=key==="filtered"?j+3:j;
          c.setRGB(attr[k]/255,attr[k+1]/255,attr[k+2]/255,T.SRGBColorSpace);
        }
        color.setXYZ(i,c.r,c.g,c.b);
        ids.push(i);
      }
      color.needsUpdate=true;
      geo.setIndex(new T.Uint32BufferAttribute(ids,1));
      state.shown=ids.length;
    }
    refresh();
  };
  return pts;
}

export function selectInitial(){
  el("photo").parentElement.lastChild.textContent="Fotografia";
  el("cloud").value="";
  const requested=new URLSearchParams(location.search).get("composition");
  el("composition").value=["gs","ground"].includes(requested)?requested:"photoStreet";
  el("preset").options[1].value="7.5,3.3,-16";
  el("preset").selectedIndex=1;
  el("preset").onchange();
}

export function place({mode,routeInfo,frames,camera,controls,target,direction,state}){
  if(mode==="top"||mode==="side"){
    const {centre,extent}=routeInfo.cloud;
    // Na vista global enquadramos os limites da nuvem. Na vista local o alvo
    // acompanha o Tesla, mesmo quando muda a direção da rua.
    const global=el("survey").checked;
    const c=global?new V(centre[0],centre[2],-centre[1]):target;
    const radius=global?1.1*Math.max(extent[0]/camera.aspect,mode==="top"?extent[1]:extent[2])+extent[1]/2:17;
    camera.position.copy(c);
    if(mode==="top")camera.position.add(new V(0,radius,.001));
    else camera.position.add(global?new V(0,0,radius):new V(-direction.z,.1,direction.x).multiplyScalar(radius));
    controls.target.copy(c);
    controls.update();
    return true;
  }
  if(mode!=="chase"||!el("arc").checked)return false;
  const distance=Number(el("distance").value);
  // Recuamos em metros ao longo da trajetória. Numa curva, recuar em linha reta
  // a partir do para-choques podia colocar a câmara atrás de uma fachada.
  const at=Math.max(0,state.arc-distance);
  const behind=routeInfo.shortChase?Math.min(-routeInfo.shortChase[0][0],Math.max(0,distance-state.arc)):0;
  const index=Math.max(1,frames.findIndex(f=>f.arc>=at));
  const a=frames[index-1],b=frames[index];
  const w=(at-a.arc)/Math.max(1e-8,b.arc-a.arc);
  camera.position.set(lerp(a.p.x,b.p.x,w),lerp(a.ground,b.ground,w)+Number(el("height").value),
    -lerp(a.p.y,b.p.y,w));
  if(behind>0){
    // Nos primeiros metros ainda não há percurso suficiente atrás do carro.
    // O segmento auxiliar prolonga apenas o caminho da câmara virtual.
    const pre=routeInfo.shortChase;
    const j=Math.max(1,pre.findIndex(p=>p[0]>=-behind));
    const a=pre[j-1],b=pre[j],f=T.MathUtils.clamp((-behind-a[0])/(b[0]-a[0]),0,1);
    camera.position.set(lerp(a[1],b[1],f),lerp(a[3],b[3],f)+Number(el("height").value),-lerp(a[2],b[2],f));
  }
  state.chaseDistance=state.arc-at+behind;
  controls.target.copy(target).addScaledVector(direction,2.9);
  // O ângulo é medido em relação à horizontal. Numa curva, a distância em linha
  // reta até ao alvo é menor do que o caminho percorrido pela estrada.
  const horizontal=Math.hypot(controls.target.x-camera.position.x,controls.target.z-camera.position.z);
  controls.target.y=camera.position.y+horizontal*Math.tan(T.MathUtils.degToRad(Number(el("pitch").value)));
  controls.update();
  return true;
}

// Fotografias, máscaras e posição relativa das seis câmaras
const names={front:"Front",back:"Rear",left_pillar:"Left pillar",right_pillar:"Right pillar",
  left_repeater:"Left repeater",right_repeater:"Right repeater"};

function frustums(cameras){
  const rig=new T.Group();
  for(const [name,cam] of Object.entries(cameras)){
    if(!cam.K)continue;
    const {K,size:[w,h]}=cam;
    const node=new T.Group();
    node.name=name;
    // Cada câmara tem uma transformação fixa em relação ao Tesla. O grupo inteiro
    // recebe a pose do veículo quando o instante de reprodução muda.
    node.applyMatrix4(new T.Matrix4().set(...cam.T_ego_cam));
    node.add(new T.AxesHelper(.45));
    // Aplicamos a inversa dos intrínsecos aos cantos da imagem. O fator 1,4 define
    // apenas o tamanho do desenho dos raios, sem alterar a abertura da câmara.
    const corners=[[0,0],[w,0],[w,h],[0,h]].map(([u,v])=>
      new T.Vector3((u-.5-K[0][2])/K[0][0],(v-.5-K[1][2])/K[1][1],1).multiplyScalar(1.4));
    const points=corners.flatMap((p,i)=>[new T.Vector3(),p,p,corners[(i+1)%4]]);
    node.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(points),
      new T.LineBasicMaterial({color:0x79f6dc})));
    rig.add(node);
  }
  return rig;
}

function boxes(svg,view,cam,rectified){
  svg.replaceChildren();
  if(!view||el("perception")?.checked===false)return;
  // No mosaico usamos píxeis do sensor. Na comparação usamos a grelha retificada,
  // que pode ter outra resolução e outro ponto principal.
  const [w,h]=rectified?cam.size:cam.native;
  svg.setAttribute("viewBox","0 0 "+w+" "+h);
  function add(tag,attrs){
    const node=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
    svg.append(node);
    return node;
  }
  if(!rectified&&el("exclusion").checked&&view.valid){
    // A máscara tem zero nas exclusões. O filtro SVG torna essas zonas visíveis
    // e deixa passar a fotografia onde o valor é 255.
    add("image",{href:"./scene/"+view.valid,width:w,height:h,filter:"url(#excluded)"});
  }
  if(!rectified&&view.instances&&el("instances")?.checked){
    add("image",{href:"./scene/"+view.instances,width:w,height:h});
  }
  const boxes=el("detections").checked;
  const classes=el("classes")?.checked??boxes, ids=el("trackIds")?.checked??boxes;
  if(!view.boxes||!(boxes||classes||ids))return;
  const occupied=[];
  for(const d of view.boxes){
    const [x,y,u,v]=d.xyxy;
    // Depois de corrigir a distorção, os lados de uma caixa podem ficar curvos.
    // A comparação usa por isso o contorno retificado guardado no passo de exportação.
    const p=rectified?d.outline:[[x,y],[u,y],[u,v],[x,v]];
    if(!p)continue;
    const uncertain=d.motion==="unknown";
    if(boxes)add("polygon",{points:p.join(" "),stroke:uncertain?"#ffc258":"#66ffe0","stroke-width":w/400,fill:"none"});
    const text=[classes?d.label:"",ids&&d.track?"#"+d.track.split("/").at(-1):"",
      uncertain&&(classes||ids&&d.track)?"?":""].filter(Boolean).join(" ");
    if(!text)continue;
    const size=w/36, length=size*(.72*text.length+.5);
    const left=Math.max(size*.2,Math.min(p[0][0],w-length));
    let base=Math.max(size*1.1,p[0][1]-.25*size);
    // Se duas etiquetas se sobrepõem, deslocamos o texto na vertical. As caixas
    // ficam nas coordenadas originais da deteção.
    const overlaps=()=>occupied.some(([x,y,r])=>left<r&&x<left+length&&Math.abs(base-y)<1.25*size);
    while(overlaps()&&base>2.4*size)base-=1.3*size;
    while(overlaps()&&base<h-1.6*size)base+=1.3*size;
    occupied.push([left,base,left+length]);
    const label=add("text",{x:left,y:base,fill:uncertain?"#ffc258":"white","font-size":size,
      "paint-order":"stroke",stroke:"#111","stroke-width":w/155});
    label.textContent=text;
  }
}

export function inspection(tl,world,state,refresh,mode){
  const rig=frustums(tl.cameras);
  world.add(rig);
  const paths=new T.Group();
  if(tl.native){
    // Centros óticos das observações reais, separados por câmara.
    for(const [index,name] of Object.keys(names).entries()){
      const offset=new T.Matrix4().set(...tl.cameras[name].T_ego_cam);
      // A translação da pose composta dá o centro ótico. Um fotograma disponível
      // apenas como fotografia não acrescenta uma pose calibrada ao trajeto.
      const points=tl.frames.filter(f=>f.views[name]&&!f.views[name].raw_only).map(f=>
        new T.Vector3().setFromMatrixPosition(new T.Matrix4().set(...f.T_we).multiply(offset)));
      const geometry=new T.BufferGeometry().setFromPoints(points);
      const color=new T.Color().setHSL(index/6,.9,.6);
      paths.add(new T.Line(geometry,new T.LineBasicMaterial({color,fog:false})));
    }
    world.add(paths);
  }
  const tiles={};
  const select=el("camera");
  for(const [name,title] of Object.entries(names)){
    const titles={front:"Frente",back:"Trás",left_pillar:"Pilar E",right_pillar:"Pilar D",left_repeater:"Repetidor E",right_repeater:"Repetidor D"};
    select.add(new Option(tl.native?titles[name]:title,name));
    const tile=document.createElement("button");
    tile.innerHTML='<img alt=""><svg></svg><span></span>';
    tile.onclick=()=>{select.value=name;el("all").checked=false;refresh();};
    el("streams").append(tile);
    tiles[name]=tile;
  }
  el("inspection").hidden=false;
  el("diagnostics").hidden=false;
  el("rigControl").hidden=false;
  el("compareObjects").hidden=!tl.semantic;
  el("showObjects").onchange=()=>{
    el("objects").checked=el("showObjects").checked;
    el("objects").dispatchEvent(new Event("change"));
  };
  for(const id of ["camera","all","detections","axes","exclusion"])el(id).onchange=refresh;
  el("immersive").onclick=()=>{
    el("all").checked=false;
    document.body.classList.toggle("immersive");
    refresh();
  };
  if(tl.perception){
    el("all").parentElement.insertAdjacentHTML("beforebegin",'<label class="p3main"><input id="perception" type="checkbox" checked>Perceção P3</label>');
    el("detections").parentElement.insertAdjacentHTML("afterend",`
      <label><input id="classes" type="checkbox" checked>Classes</label>
      <label><input id="trackIds" type="checkbox" checked>IDs locais</label>`);
    el("detections").checked=true;
    el("objects").parentElement.insertAdjacentHTML("afterend",`
      <div id="estimates">
        <label><input id="positions" type="checkbox">Posições</label>
        <label><input id="paths" type="checkbox">Trajetórias</label>
        <label><input id="moving" type="checkbox" checked>Em movimento</label>
        <label><input id="stationary" type="checkbox" checked>Estacionários</label>
        <label><input id="unknown" type="checkbox" checked>Incerto</label>
        <output id="estimatesInfo"></output>
      </div>`);
    for(const id of ["perception","classes","trackIds","positions","paths","moving","stationary","unknown"]){
      el(id).onchange=refresh;
    }
    if(tl.motionCorrection){
      const label=el("unknown").parentElement;
      label.lastChild.textContent="◆ Incertos";
      label.title="O losango indica uma posição incerta. O ponto de interrogação nas fotografias identifica movimento incerto.";
    }
  }
  if(tl.classical){
    const boxes=el("detections").parentElement;
    boxes.hidden=false;
    boxes.lastChild.textContent="Deteções 2D";
    boxes.insertAdjacentHTML("afterend",'<label><input id="instances" type="checkbox">Instâncias</label>');
    el("instances").onchange=refresh;
    if(tl.traffic){
      el("instances").checked=true;
      el("showObjects").checked=el("objects").checked;
      el("showObjects").parentElement.lastChild.textContent="Modelos 3D";
      el("objects").addEventListener("change",()=>{el("showObjects").checked=el("objects").checked;});
    }
  }
  const tilesRoot=el("streams");
  let previous="";
  return frame=>{
    const name=select.value,view=frame.views[name],cam=tl.cameras[name];
    const supported=!!(view?.rectified&&cam?.K);
    const grid=el("all").checked;
    // A posição da câmara virtual pode variar sem mudar de fotografia. Esta chave
    // evita reconstruir os seis painéis e as anotações em cada desenho 3D.
    const key=[name,frame.frame_seq_no,grid,el("instances")?.checked,el("detections").checked,el("exclusion").checked,el("classes")?.checked,el("trackIds")?.checked,el("perception")?.checked,state.mode].join("/");
    rig.visible=el("axes").checked&&state.mode!=="compare"&&!grid;
    paths.visible=rig.visible&&el("route").checked;
    if(rig.visible){
      new T.Matrix4().set(...frame.T_we).decompose(rig.position,rig.quaternion,rig.scale);
      for(const node of rig.children)node.visible=!!frame.views[node.name]?.rectified;
    }
    if(previous!==key){
      previous=key;
      const covered=!tl.motionCorrection||!tl.motionWindows||tl.motionWindows.some(([a,b])=>a<=frame.t&&frame.t<=b);
      state.camera=name;
      state.photoTime=frame.t;
      state.calibrated=supported;
      state.knot=frame.knot;
      const btn=document.querySelector('[data-mode="compare"]');
      btn.disabled=!supported&&!tl.native;
      if(tl.native){
        el("quality").textContent=frame.frame_seq_no+" · "+(!view?"Sem fotografia neste instante":view.raw_only?"Só fotografia":tl.classical?(frame.knot?"Nó da trajetória":"Pose interpolada"):view.supplied?"Pose fornecida":"Pose interpolada")+" · "+
          ({train:"treino",eval:"avaliação",guard:"guarda",test:"teste"}[frame.split]??frame.split);
        if(tl.motionCorrection&&view)el("quality").textContent+=" · foto a "+frame.t.toFixed(3)+" s";
        el("split").hidden=el("divider").hidden=!supported;
      }
      el("rawMask").hidden=state.mode==="compare"&&!grid;
      if(grid&&state.mode==="compare"){mode("chase");return;}
      document.body.classList.toggle("grid",grid);
      tilesRoot.hidden=!grid;
      for(const [id,tile] of Object.entries(tiles)){
        const obs=frame.views[id],img=tile.querySelector("img");
        tile.hidden=!grid&&id!==name;
        if(tile.hidden)continue;
        tile.querySelector("span").textContent=select.querySelector('[value="'+id+'"]').text+" · "+(obs?
          (tl.native?"original · ":"raw · ")+frame.frame_seq_no+" · "+obs.local_t.toFixed(3)+" s"+
          (!covered&&el("perception").checked?" · sem inferência":el("exclusion").checked&&!obs.valid?" · mask missing":"") :tl.native?"sem observação":"missing / unsynchronized");
        // Escondemos tanto a fotografia anterior como as suas deteções. A nova camada
        // SVG só pode aparecer depois de a imagem do mesmo instante estar carregada.
        img.hidden=true;
        const svg=tile.querySelector("svg");
        svg.style.visibility="hidden";
        boxes(svg,covered?obs:null,tl.cameras[id],false);
        if(obs){
          const path="./scene/"+obs.raw;
          img.onload=()=>{
            if(img.getAttribute("src")===path&&img.complete&&img.naturalWidth){
              img.hidden=false;
              svg.style.visibility="visible";
            }
          };
          img.onerror=()=>tile.querySelector("span").textContent=names[id]+" · unavailable";
          if(img.getAttribute("src")===path&&img.complete)img.onload();
          else img.src=path;
        }
      }

      // O mosaico e a janela pequena partilham os mesmos elementos. Movê-los entre
      // os dois contentores preserva a imagem já carregada e a seleção da câmara.
      if(grid&&el("cameraTile").childElementCount)tilesRoot.replaceChildren(...Object.values(tiles));
      for(const [id,tile] of Object.entries(tiles)){
        const container=(!grid&&id===name)?el("cameraTile"):tilesRoot;
        if(tile.parentElement!==container)container.append(tile);
      }
      el("cameraTile").hidden=!el("photo").checked||grid;
      el("showObjects").checked=el("objects").checked;
      boxes(el("outlines"),supported&&covered?view:null,cam,true);
    }
    return view;
  };
}

// Gaussianas, projeção e composição com a estrada fotográfica
export async function splats({tl,scene,world,renderer,state,refresh,fail}){
  const {SparkRenderer,SplatMesh}=await import("./spark.js");
  const spark=new SparkRenderer({renderer,onDirty:refresh,sortRadial:false,enableLod:false,
    accumExtSplats:true,preBlurAmount:.3,blurAmount:0,minAlpha:1/255,maxStdDev:3.34,maxPixelRadius:4096});
  scene.add(spark);
  const select=el("variant"), loaded=new Map();
  for(const key of Object.keys(tl.gaussians))select.add(new Option(tl.gaussians[key].label,key));
  async function change(){
    const variant=select.value;
    if(variant&&el("cloud").value){
      el("cloud").value="";
      el("cloud").dispatchEvent(new Event("change"));
    }
    select.disabled=true;
    try{
      // Cada PLY é carregado na primeira seleção. Nas visitas seguintes basta mudar
      // a visibilidade, sem voltar a descodificar o modelo nem o duplicar na cena.
      if(variant&&!loaded.has(variant)){
        const meta=tl.gaussians[variant];
        el("status").textContent="A carregar "+variant+"…";
        el("status").hidden=false;
        const mesh=new SplatMesh({url:"./scene/"+meta.file,extSplats:true,raycastable:false,lod:false});
        await mesh.initialized;
        if(mesh.numSplats!==meta.count)throw Error("Gaussian count mismatch: "+mesh.numSplats);
        loaded.set(variant,mesh);
        world.add(mesh);
      }
      for(const [id,mesh] of loaded)mesh.visible=id===variant;
      spark.visible=!!variant;
      state.gaussians=tl.gaussians[variant]?.count??0;
      state.variant=variant;
      el("count").textContent=state.gaussians.toLocaleString("en-US")+" GS";
      el("status").hidden=true;
      refresh();
    }finally{select.disabled=false;}
  }
  select.onchange=()=>change().catch(fail);
  select.value=tl.hybrid?.default??Object.keys(tl.gaussians)[0];
  await change();
  return spark;
}

function matchProjection(spark){
  const mat=spark.material;
  // Uma Gaussiana centrada fora da janela pode projetar uma elipse que ainda a atravessa.
  // Para calcular o Jacobiano usamos o mesmo limite do gsplat 1.5.3 (cuda/include/Utils.cuh).
  // O limite aplica-se à derivada da projeção e mantém a posição original do centro.
  const jacobian="vec2 J2 = -(J1 * viewCenter.xy) * invZ;";
  if(!mat.vertexShader.includes(jacobian))throw Error("Unexpected Spark projection");
  spark.clipXY=1e4;
  spark.maxPixelRadius=1e6;
  mat.vertexShader=mat.vertexShader.replace(jacobian,`
    vec2 projected=clamp(clipCenter.xy/clipCenter.w,vec2(-1.3),vec2(1.3));
    vec2 bounded=(projected+projectionMatrix[2].xy)*clipCenter.w/
      vec2(projectionMatrix[0][0],projectionMatrix[1][1]);
    vec2 J2 = -(J1 * bounded) * invZ;`);
}

// A estrada já saiu do exportador nos eixos do Three.js (X, Z, −Y). Por isso
// entra diretamente em scene. Uma segunda rotação com o grupo world deitaria
// a estrada de lado em relação às fachadas e aos veículos.
export async function setupHybrid(tl,spark,scene,layers,refresh,state,fail){
  matchProjection(spark);
  const select=el("composition");
  const tools=document.createElement("button");
  tools.id="mapOptions";
  tools.title="Câmaras, perceção, máscaras e nuvens de pontos";
  function expand(open){
    tools.setAttribute("aria-expanded",String(open));
    tools.textContent=open?"Opções −":"Opções ＋";
  }
  expand(false);
  tools.onclick=()=>{expand(tools.getAttribute("aria-expanded")!=="true");refresh();};
  el("variant").after(tools);
  const points=el("cloud");
  points.onchange=async()=>{
    if(!points.value||points.disabled)return;
    points.disabled=true;
    try{
      // A nuvem só é pedida na primeira utilização. Depois de carregar, cloud instala
      // o novo tratamento da seleção e aplicamo-lo logo à opção que originou o pedido.
      layers.points.add(await cloud(tl,state,refresh));
      points.onchange();
    }catch(error){fail(error);}
    finally{points.disabled=false;}
  };

  const road=(await new GLTFLoader().loadAsync("./scene/"+tl.presentation.road)).scene;
  scene.add(road);
  el("variant").addEventListener("change",()=>{
    select.value="photoStreet";
    select.onchange();
  });
  select.onchange=()=>{
    points.value="";
    points.onchange();
    refresh();
  };
  const notes={
    density:"Azul a vermelho · de 1 m a 1 cm entre pontos",
    groundCloud:"Verde · ±15 cm da superfície estimada",
    dynamic:"Verde · estático / amarelo · incerto / vermelho · provável móvel",
    ground:"Estrada contínua · regiões sem fotografia fiável têm material neutro"
  };
  return ()=>{
    const cloud=state.cloud||"",m=select.value;
    state.composition=m;
    // A nuvem pode ser inspecionada isoladamente. Sem ela, o seletor permite
    // mostrar só as Gaussianas, só o piso ou a combinação usada na apresentação.
    state.photoRoad=road.visible=!cloud&&m!=="gs";
    layers.points.visible=!!cloud;
    spark.visible=!cloud&&m!=="ground";
    el("count").textContent=cloud?state.shown.toLocaleString("pt-PT")+" pts":spark.visible?
      state.gaussians.toLocaleString("pt-PT")+" GS":select.selectedOptions[0].text;
    const note=tl.gaussianMap&&!cloud&&(m==="gs"||m==="photoStreet")?
        state.mode==="tour"?"Voo virtual · ▶ para percorrer · Livre para parar e explorar · H oculta os controlos":
        (state.mode==="map"?"Roda para aproximar · Botão direito para deslocar · Mapa repõe a vista · H oculta os controlos":
        "Arraste para rodar · Roda para aproximar · Livre com WASD e Q/E · H oculta os controlos"):
        cloud==="original"||cloud==="filtered"?
        (cloud==="original"?"RGB do MATLAB · percurso completo":"Apoio estático · imagens de treino"):
        notes[cloud==="ground"?"groundCloud":cloud||m];
    if(!state.playing)el("fps").textContent="Pausa";
    el("key").hidden=!note;
    if(note)el("key").textContent=note;
  };
}
