// Adapted part instancing from FaceNinja viewer3d.html, Apache-2.0.
// Geometry, bounded track lookup, road atlas and isolation controls added for Oeiras.
import * as T from "three";
const V=T.Vector3;
const traffic={car:"sedan",truck:"boxtruck",bus:"bus",motorcycle:"motorcycle",bicycle:"bicycle"};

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

async function surface(tl){
  const texture=await new T.TextureLoader().loadAsync("./scene/"+tl.atlas.texture);
  texture.colorSpace=T.SRGBColorSpace;
  texture.anisotropy=4;
  const [a,b,c]=tl.plane;
  const geometry=new T.BufferGeometry().setFromPoints(tl.atlas.corners_xy.map(([x,y])=>new V(x,y,a*x+b*y+c+.045)));
  geometry.setAttribute("uv",new T.Float32BufferAttribute([0,1,1,1,1,0,0,0],2));
  geometry.setIndex([0,2,1,0,3,2]);
  return new T.Mesh(geometry,new T.MeshBasicMaterial({map:texture,alphaTest:.5,side:T.DoubleSide}));
}

function at(track,t,limit){
  const p=track.positions;
  if(t<p[0][0]||t>p.at(-1)[0])return null;
  const j=p.findIndex(s=>s[0]>=t);
  const position=k=>new V(...p[k].slice(1));
  if(t===p[j][0])return position(j);
  if(track.unavailable?.some(t=>p[j-1][0]<t&&t<p[j][0]))return null;
  const dt=p[j][0]-p[j-1][0];
  return dt>limit?null:position(j-1).lerp(position(j),(t-p[j-1][0])/dt);
}

async function batch(label,tracks,model,parent){
  const name=tracks[0].asset_id?"asset-"+tracks[0].asset_id:traffic[label];
  const template=name?await model(name,0xffb443):symbol(label);
  if(traffic[label]){
    template.traverse(m=>{
      if(m.isMesh && m.material.color)m.material.color.lerp(new T.Color(0xff9f2d),.3);
    });
  }
  const box=new T.Box3().setFromObject(template,true);
  const size=box.getSize(new V());
  template.position.z-=box.min.z;
  template.updateMatrixWorld(true);
  const parts=[];
  template.traverse(m=>{
    if(!m.isMesh)return;
    const mesh=new T.InstancedMesh(m.geometry,m.material,tracks.length);
    mesh.frustumCulled=false;
    mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
    parent.add(mesh);
    parts.push({mesh,local:m.matrixWorld.clone()});
  });
  return (time,limit,masks)=>{
    const seen=[];
    let n=0;
    for(const tr of tracks){
      const p=at(tr,time,limit);
      if(!p)continue;
      const yaw=tr.yaw_rad;
      // The visible rear support is a provisional anchor, not a measured centre.
      if(tr.anchor!=="ground_center"&&traffic[label])p.addScaledVector(new V(Math.cos(yaw),Math.sin(yaw),0),tr.dimensions_m[0]/2);
      p.z+=.055;
      masks.push({p,yaw,size:tr.dimensions_m});
      const scale=new V(...tr.dimensions_m).divide(size);
      const mat=new T.Matrix4().compose(p,new T.Quaternion().setFromAxisAngle(new V(0,0,1),yaw),scale);
      for(const part of parts)part.mesh.setMatrixAt(n,mat.clone().multiply(part.local));
      n++;
      seen.push(tr.source+" "+label+" · "+tr.motion+(tr.display_yaw?" · display yaw":""));
    }
    for(const {mesh} of parts){mesh.count=n;mesh.instanceMatrix.needsUpdate=true;}
    return seen;
  };
}

// Display-only cutouts. Suppress fragments in the local support volume of a
// currently drawn model, leaving the original mesh, photos and SPZ untouched.
function exclusions(groups,capacity){
  const n=Math.max(1,capacity);
  const count={value:0};
  const bounds={value:Array.from({length:n},()=>new T.Vector4())};
  const frames={value:Array.from({length:n},()=>new T.Vector4())};
  for(const g of groups)g?.traverse(m=>{
    if(!m.material)return;
    m.material.onBeforeCompile=shader=>{
      Object.assign(shader.uniforms,{activeCount:count,boxes:bounds,axes:frames});
      shader.vertexShader="varying vec3 enu;\n"+shader.vertexShader.replace("#include <project_vertex>",`
        #include <project_vertex>
        vec3 wp=(modelMatrix*vec4(transformed,1.0)).xyz;
        enu=vec3(wp.x,-wp.z,wp.y);`);
      shader.fragmentShader=`
        varying vec3 enu;
        uniform vec4 boxes[${n}],axes[${n}];
        uniform int activeCount;
      `+shader.fragmentShader.replace("#include <clipping_planes_fragment>",`
        #include <clipping_planes_fragment>
        for(int i=0;i<activeCount;i++){
          vec3 d=enu-boxes[i].xyz;
          vec4 axis=axes[i];
          if(d.z>0.06 && d.z<boxes[i].w && abs(dot(d.xy,axis.xy))<axis.z &&
              abs(dot(d.xy,vec2(-axis.y,axis.x)))<axis.w) discard;
        }`);
    };
    m.material.customProgramCacheKey=()=>"exclude-"+n;
  });
  return masks=>{
    count.value=masks.length;
    masks.forEach(({p,yaw,size},i)=>{
      bounds.value[i].set(p.x,p.y,p.z,size[2]+.45);
      frames.value[i].set(Math.cos(yaw),Math.sin(yaw),size[0]/2+1.25,size[1]/2+.45);
    });
  };
}

function referenceGrid(tl){
  const [a,b,c]=tl.plane;
  // Analytic lines on the provisional plane avoid long segments crossing the near clip.
  const grid=new T.Mesh(new T.PlaneGeometry(110,110),new T.ShaderMaterial({
    transparent:true,depthWrite:false,side:T.DoubleSide,
    vertexShader:`
      varying vec2 meters;
      void main(){
        meters=position.xy;
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
      }`,
    fragmentShader:`
      varying vec2 meters;
      void main(){
        vec2 stepSize=max(fwidth(meters),vec2(.0001));
        vec2 distanceToLine=abs(fract(meters+.5)-.5)/stepSize;
        float coverage=1.-smoothstep(.0,1.1,min(distanceToLine.x,distanceToLine.y));
        float fade=1.-smoothstep(.12,.6,max(stepSize.x,stepSize.y));
        gl_FragColor=vec4(.37,.60,.69,coverage*fade*.48);
      }`
  }));
  const mid=tl.frames[Math.floor(tl.frames.length/2)].p;
  grid.position.set(mid.x,mid.y,c+a*mid.x+b*mid.y-.03);
  grid.quaternion.setFromUnitVectors(new V(0,0,1),new V(-a,-b,1).normalize());
  return grid;
}

export async function overlays({tl,layer,model,fetchLocal,el,layers}){
  if(tl.atlas){
    el("road").checked=true;
    layer("road",await surface(tl));
  }
  if(!tl.semantic)return ()=>{};
  const data=await (await fetchLocal(tl.semantic)).json();
  const group=new T.Group(), updates=[];
  if(tl.world && Object.keys(tl.world).some(k=>data.world?.[k]!==tl.world[k]))
    throw Error("Object world mismatch");
  const groups=new Map();
  for(const track of data.tracks){
    const key=JSON.stringify([track.label,track.asset_id]);
    if(!groups.has(key))groups.set(key,[]);
    groups.get(key).push(track);
  }
  for(const tracks of groups.values()){
    updates.push(await batch(tracks[0].label,tracks,model,group));
  }
  layer("objects",group);
  const mask=exclusions([layers.mesh,layers.points],data.tracks.length);
  group.add(referenceGrid(tl));
  return time=>{
    const cuts=[];
    el("legend").hidden=!group.visible;
    if(group.visible){
      const seen=updates.flatMap(fn=>fn(time,data.max_gap_s,cuts));
      el("legend").textContent=(seen.join("  /  ")||"No supported positions")+"  ·  1 m grid";
    }
    mask(cuts);
  };
}
