// Adapted part instancing from FaceNinja viewer3d.html, Apache-2.0.
// Geometry, bounded track lookup, motion classes and uncertainty markers added for Oeiras.
import * as T from "three";
const V=T.Vector3;
const traffic={car:"sedan",truck:"boxtruck",bus:"bus",motorcycle:"motorcycle",bicycle:"bicycle"};

// Para as classes sem modelo usamos formas simples. A geometria destes símbolos
// é ilustrativa e não representa uma medição das dimensões de cada objeto.
function symbol(label){
  const g=new T.Group();
  function add(geo,color,z){
    const part=new T.Mesh(geo,new T.MeshStandardMaterial({color}));
    part.position.z=z;
    g.add(part);
    return part;
  }
  if(label==="person"){
    add(new T.CapsuleGeometry(.22,.82),0xf3be65,.77).rotation.x=Math.PI/2;
    add(new T.SphereGeometry(.18),0xffd090,1.58);
  }else if(label==="stop sign"||label==="traffic light"){
    add(new T.CylinderGeometry(.04,.04,2),0x92a6b0,1).rotation.x=Math.PI/2;
    if(label==="stop sign")add(new T.CylinderGeometry(.4,.4,.06,8),0xd14343,2.4).rotation.z=Math.PI/2;
    else{
      add(new T.BoxGeometry(.3,.4,1.1),0x263336,2.55);
      for(const z of [2.22,2.55,2.88])add(new T.SphereGeometry(.12),0xa7b5be,z).position.x=-.14;
    }
  }else throw Error("No template for "+label);
  return g;
}

// Cada amostra contém tempo no relógio frontal, X, Y e Z. Quando existe,
// o quinto valor dá a orientação nesse instante, em radianos.
function at(track,t,limit){
  const p=track.positions;
  if(!p.length||t<p[0][0]||t>p.at(-1)[0])return null;
  let lo=0, hi=p.length-1;
  while(lo<hi){
    const mid=(lo+hi)>>1;
    if(p[mid][0]<t)lo=mid+1;else hi=mid;
  }
  const b=p[lo], yaw=b.length>4?b[4]:track.yaw_rad;
  if(t===b[0])return {point:new V().fromArray(b,1),yaw};
  const a=p[lo-1], dt=b[0]-a[0];
  // Duas observações próximas podem estar separadas por uma falha explícita.
  // Interpolar nesse intervalo faria o objeto atravessar uma oclusão sem apoio.
  if(dt>limit||track.unavailable?.some(m=>a[0]<m&&m<b[0]))return null;
  const f=(t-a[0])/dt;
  const point=new V().fromArray(a,1).lerp(new V().fromArray(b,1),f);
  const start=a.length>4?a[4]:track.yaw_rad;
  if(!Number.isFinite(start)||!Number.isFinite(yaw))return {point,yaw:null};
  // Passar de 179° para −179° representa uma viragem de 2°. O par seno e cosseno
  // permite escolher a rotação mais curta mesmo ao cruzar esse limite.
  const turn=yaw-start;
  return {point,yaw:start+f*Math.atan2(Math.sin(turn),Math.cos(turn))};
}

function supportsModel(tr){
  // Um contacto numa roda ainda não fixa o centro da base do veículo. Para colocar
  // uma carroçaria precisamos também das dimensões, da orientação e da classe de movimento.
  return ["stationary","moving"].includes(tr.motion)&&tr.anchor==="ground_center"&&
    !tr.display_yaw&&!tr.display_offset&&tr.dimensions_m?.length===3&&
    tr.dimensions_m.every(x=>Number.isFinite(x)&&x>0)&&
    tr.positions.every(p=>Number.isFinite(p.length>4?p[4]:tr.yaw_rad));
}

async function batch(label,tracks,model,parent,audit){
  const name=tracks[0].asset_id?"asset-"+tracks[0].asset_id:traffic[label];
  const template=name?await model(name,0xffb443):symbol(label);
  const box=new T.Box3().setFromObject(template,true);
  const size=box.getSize(new V());
  template.position.z-=box.min.z;
  template.updateMatrixWorld(true);
  // Cada peça do GLB é partilhada pelos objetos do mesmo tipo. Guardamos a sua
  // transformação local para que rodas e carroçaria se movam em conjunto.
  const parts=[];
  template.traverse(m=>{
    if(!m.isMesh)return;
    const mesh=new T.InstancedMesh(m.geometry,m.material,tracks.length);
    mesh.frustumCulled=false;
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    parent.add(mesh);
    parts.push({mesh,local:m.matrixWorld.clone()});
  });
  const probe=audit&&parts.find(p=>p.local.determinant()!==0);
  return (time,limit,linked,active)=>{
    let n=0;
    for(const tr of tracks){
      if(active&&!document.getElementById(tr.motion).checked)continue;
      const sample=at(tr,time,limit);
      if(!sample)continue;
      const {point:p,yaw}=sample;
      // Câmaras diferentes podem ver o mesmo carro. Partilhamos o conjunto de
      // associações já desenhadas entre todos os grupos deste instante.
      if(linked && tr.association!=null){
        if(linked.has(tr.association))continue;
        linked.add(tr.association);
      }

      // A posição, o rumo e as dimensões já foram ajustados em metros. Só o modelo
      // visual é redimensionado para caber na caixa correspondente.
      active.push({tr,point:p.clone(),yaw});
      const scale=new V(...tr.dimensions_m).divide(size);
      const mat=new T.Matrix4().compose(p,new T.Quaternion().setFromAxisAngle(new V(0,0,1),yaw),scale);
      for(const part of parts)part.mesh.setMatrixAt(n,mat.clone().multiply(part.local));
      if(probe&&active){
        // Para a verificação, lemos a matriz realmente enviada ao desenho e retiramos
        // a transformação própria da peça. Sobra a pose do veículo na cena.
        const matrix=new T.Matrix4();
        probe.mesh.getMatrixAt(n,matrix);
        probe.mesh.updateWorldMatrix(true,false);
        matrix.multiply(probe.local.clone().invert()).premultiply(probe.mesh.matrixWorld);
        active.at(-1).instance=matrix.toArray();
      }
      n++;
    }
    // Só as primeiras n instâncias receberam uma pose neste instante. As restantes
    // podem conter matrizes antigas e ficam fora do desenho.
    for(const {mesh} of parts){mesh.count=n;mesh.instanceMatrix.needsUpdate=true;}
  };
}

export async function overlays({tl,layer,model,fetchLocal,el}){
  const data=await (await fetchLocal(tl.semantic)).json();
  const group=new T.Group(), updates=[];
  if(tl.world && Object.keys(tl.world).some(k=>data.world?.[k]!==tl.world[k]))
    throw Error("Object world mismatch");
  const groups=new Map(), uncertain=new Set();
  if(tl.motionCorrection&&!(data.max_gap_s>0&&Number.isFinite(data.max_gap_s)))
    throw Error("Missing temporal support limit");
  for(const track of data.tracks){
    if(tl.motionCorrection){
      if(track.positions.some((p,i)=>![4,5].includes(p.length)||!p.slice(0,4).every(Number.isFinite)||
            (i&&p[0]<=track.positions[i-1][0])||track.unavailable?.includes(p[0])))
        throw Error("Invalid motion samples for "+track.id);
      // Preservamos os contactos incertos para inspeção, mesmo sem dados suficientes
      // para escolher a posição e a orientação de um modelo.
      if(!supportsModel(track)){
        uncertain.add(track);
        continue;
      }
    }
    const key=JSON.stringify([track.label,track.asset_id]);
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(track);
  }
  const audit=tl.motionCorrection&&new URLSearchParams(location.search).has("auditMotion");
  for(const tracks of groups.values()){
    updates.push(await batch(tracks[0].label,tracks,model,group,audit));
  }
  if(tl.traffic)el("objects").checked=true;
  layer("objects",group);
  return perception(data,group,updates,el,tl,uncertain);
}

// Os marcadores e as trajetórias usam o mesmo mundo métrico dos modelos. Rodar
// a câmara de observação não altera as estimativas da perceção.
function perception(data,group,updates,el,tl,uncertain){
  const corrected=tl.motionCorrection;
  const marks=new T.Group();
  group.parent.add(marks);
  const colours={moving:0x47e9c7,stationary:0x6cb6ff,unknown:0xffc258};
  const source={motion:"velocidade",footprint:"contorno","footprint+motion":"contorno e velocidade"};
  const labels={moving:"móvel",stationary:"parado",unknown:"incerto"};
  const sphere=new T.SphereGeometry(.16,12,8), diamond=new T.OctahedronGeometry(.26);
  const markers=new Map();
  for(const tr of data.tracks){
    const raw=uncertain.has(tr), color=colours[raw?"unknown":tr.motion];
    const marker=new T.Mesh(raw?diamond:sphere,new T.MeshBasicMaterial({color}));
    const vertices=[], ends=[];
    // Um losango marca uma observação incerta. Unir estes contactos sugeriria uma
    // trajetória que o ajuste não conseguiu confirmar.
    for(let i=1;!raw&&i<tr.positions.length;i++){
      const a=tr.positions[i-1], b=tr.positions[i];
      if(b[0]-a[0]>data.max_gap_s||tr.unavailable?.some(t=>a[0]<t&&t<b[0]))continue;
      for(const [,x,y,z] of [a,b])vertices.push(new V(x,y,z+.13));
      ends.push(b[0]);
    }
    const path=new T.LineSegments(new T.BufferGeometry().setFromPoints(vertices),new T.LineBasicMaterial({color}));
    marks.add(path,marker);
    markers.set(tr,{path,marker,ends});
  }
  el("objects").parentElement.lastChild.textContent="Modelos 3D";
  el("objects").parentElement.title="Posições estimadas pela Pessoa 3. Dimensões típicas por classe.";
  return time=>{
    // Fora das janelas processadas, a ausência de objetos significa que não há
    // resultados disponíveis. A legenda distingue esse caso de uma rua sem deteções.
    const covered=!corrected||!tl.motionWindows||tl.motionWindows.some(([a,b])=>a<=time&&time<=b);
    const enabled=el("perception").checked&&covered;
    group.visible=enabled&&el("objects").checked;
    const showUncertain=corrected&&enabled&&el("unknown").checked;
    const estimates=enabled&&(el("paths").checked||el("positions").checked);
    marks.visible=estimates||showUncertain;
    const active=[], linked=new Set();
    if(group.visible||estimates){
      for(const draw of updates)draw(time,data.max_gap_s,linked,active);
    }
    // Os primeiros elementos têm pose suficiente para um modelo. Os contactos
    // incertos entram depois e são contabilizados separadamente.
    const models=active.length;
    if(showUncertain){
      for(const tr of uncertain){
        if(tr.association!=null&&linked.has(tr.association))continue;
        const sample=at(tr,time,data.max_gap_s);
        if(!sample)continue;
        if(tr.association!=null)linked.add(tr.association);
        active.push({tr,point:sample.point});
      }
    }
    for(const {marker,path} of markers.values())marker.visible=path.visible=false;
    const text=[];
    for(const {tr,point} of active){
      const {marker,path,ends}=markers.get(tr);
      marker.position.copy(point);
      const raw=uncertain.has(tr);
      marker.position.z+=raw ? .26 : .18;
      marker.visible=raw||el("positions").checked;
      path.visible=!raw&&el("paths").checked;
      // Cada segmento usa dois vértices. Desenhamos só os segmentos já terminados
      // para que a trajetória não antecipe os movimentos seguintes.
      const stop=ends.findIndex(t=>t>time);
      path.geometry.setDrawRange(0,2*(stop<0?ends.length:stop));
      const id=tr.id.split("/").slice(1).join(" #")||tr.id;
      const association=tr.association!=null?" · grupo "+String(tr.association).split("/").at(-1):"";
      // Num veículo parado, o eixo longitudinal pode ser conhecido sem se conseguir
      // distinguir qual das extremidades corresponde à frente.
      const origin=corrected&&tr.motion==="stationary"?"eixo, frente incerta":
        source[tr.yaw_source]||(corrected?"orientação estimada":"ângulo ilustrativo");
      text.push(id+association+" · "+(raw?"posição incerta":labels[tr.motion]+" · "+origin));
    }
    const state=window.reality;
    state.semanticTime=time;
    state.motionCovered=covered;
    state.trafficObjects=group.visible?active.slice(0,models).map(({tr,point,yaw,instance})=>({
      id:tr.id,label:tr.label,xyz:point.toArray(),yaw,yawSource:tr.yaw_source,
      motion:tr.motion,dimensions:tr.dimensions_m,association:tr.association,instance,
      yawAmbiguous:!!corrected&&tr.motion==="stationary"
    })):[];
    state.uncertaintyMarkers=active.slice(models).map(({tr,point})=>({
      id:tr.id,label:tr.label,xyz:point.toArray(),motion:tr.motion,anchor:tr.anchor,association:tr.association
    }));
    state.trafficCount=state.trafficObjects.length;
    state.positionCount=active.filter(({tr})=>markers.get(tr).marker.visible).length;
    state.pathCount=active.filter(({tr})=>{
      const {path}=markers.get(tr);
      return path.visible&&path.geometry.drawRange.count>0;
    }).length;
    el("estimatesInfo").textContent=!covered&&el("perception").checked?
      "Sem inferência neste intervalo":text.join("\n");
    el("legend").hidden=!(group.visible||marks.visible);
    const count=corrected?state.uncertaintyMarkers.length:active.filter(({tr})=>tr.motion==="unknown").length;
    el("legend").textContent=active.length?
      active.length+" posições estimadas · "+count+" de movimento incerto":"Sem posições neste instante";
  };
}
