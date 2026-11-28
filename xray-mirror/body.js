import * as THREE from './lib/three.module.min.js';
import { AdaptiveFilter, visiblePoint } from './tracking.js';

const normal = new THREE.Vector3(0, 0, 1);
const up = new THREE.Vector3(0, 1, 0);
const profile = [[0,0],[0.8,0.015],[1,0.06],[0.8,0.14],[0.47,0.28],[0.42,0.5],[0.5,0.75],[0.85,0.9],[1,0.95],[0.7,0.99],[0,1]];
const boneGeometry = new THREE.LatheGeometry(profile.map(([r,y]) => new THREE.Vector2(r,y)), 16);
const jointGeometry = new THREE.SphereGeometry(1, 16, 12);
const muscleGeometry = new THREE.SphereGeometry(1, 20, 14);
const vertebraGeometry = new THREE.TorusGeometry(0.75, 0.28, 8, 16);
const mid = (a,b,t=0.5) => new THREE.Vector3().lerpVectors(a,b,t);

function segment(mesh,a,b,r,flat=0.85) {
  const dir = new THREE.Vector3().subVectors(b,a), length = dir.length();
  mesh.visible = length > 0.001;
  mesh.position.copy(a); mesh.quaternion.setFromUnitVectors(up, dir.normalize());
  mesh.scale.set(r,length,r*flat);
}
function fusiform(mesh,a,b,r,flat=0.6) {
  segment(mesh,a,b,r,flat); mesh.position.lerpVectors(a,b,0.5); mesh.scale.y *= 0.44;
}

export class BodyOverlay {
  constructor(scene, focal) {
    this.focal = focal; this.root = new THREE.Group(); scene.add(this.root);
    this.neck = new THREE.Group(); this.body = new THREE.Group(); this.root.add(this.neck,this.body);
    this.neck.visible = this.body.visible = false;
    this.xrayMaterials = {};
    this.parts = []; this.anchors = []; this.has = false; this.seen = 0; this.lm = null;
    this.points = Array.from({length:33},()=>new THREE.Vector3());
    this.filters = Array.from({length:33},()=>[new AdaptiveFilter(2.5,8),new AdaptiveFilter(2.5,8),new AdaptiveFilter(2.5,0.08)]);
    this.depthFilter = new AdaptiveFilter(2,0.07);
    this.cervical = Array.from({length:7},()=>this.mesh(vertebraGeometry,this.neck,'skull'));
    this.neckMuscles = Array.from({length:2},()=>this.mesh(muscleGeometry,this.neck,'muscles'));
    this.limbs = [[11,13,0.052,'Húmero'],[12,14,0.052,'Húmero'],[13,15,0.034,'Radio'],[14,16,0.034,'Radio'],[23,25,0.075,'Fémur'],[24,26,0.075,'Fémur'],[25,27,0.048,'Tibia'],[26,28,0.048,'Tibia'],[27,31,0.04,'Huesos del pie'],[28,32,0.04,'Huesos del pie']].map(([a,b,r,name])=>({a,b,r,name,bone:this.mesh(boneGeometry,this.body,'skull'),muscle:this.mesh(muscleGeometry,this.body,'muscles')}));
    this.paired = [[13,15],[14,16],[25,27],[26,28]].map(([a,b])=>({a,b,bone:this.mesh(boneGeometry,this.body,'skull')}));
    this.joints = [11,12,13,14,23,24,25,26,27,28].map(i=>({i,mesh:this.mesh(jointGeometry,this.body,'skull')}));
    this.torso = new THREE.Group(); this.body.add(this.torso);
    this.spine = Array.from({length:17},(_,i)=>{
      const m=this.mesh(vertebraGeometry,this.torso,'skull');
      m.rotation.x=Math.PI/2; m.position.set(0,-0.1-i*0.048,-0.12+0.06*Math.sin(i/16*Math.PI*2)); m.scale.setScalar(0.075+i*0.002); return m;
    });
    // Twelve pairs of curved ribs; the lower two pairs end before the sternum.
    for(let side of [-1,1]) for(let i=0;i<12;i++) {
      const y=-0.12-i*0.045, width=0.65+0.25*Math.sin((i+1)/13*Math.PI);
      const pts=[]; const end=i<10?Math.PI:Math.PI*0.72;
      for(let j=0;j<=28;j++) {
        const a=j/28*end;
        pts.push(new THREE.Vector3(side*(0.08+Math.sin(a)*width),y-Math.sin(a)*0.075, -Math.cos(a)*0.27));
      }
      this.mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts),32,0.018,8,false),this.torso,'skull');
    }
    const sternum=this.mesh(boneGeometry,this.torso,'skull'); segment(sternum,new THREE.Vector3(0,-0.12,0.27),new THREE.Vector3(0,-0.58,0.27),0.065);
    for(const side of [-1,1]) {
      const clavicle=this.mesh(boneGeometry,this.torso,'skull'); segment(clavicle,new THREE.Vector3(0,-0.04,0.23),new THREE.Vector3(side*0.94,-0.015,0),0.045);
      // Curved iliac wings and pubic arch, kept open around the pelvis.
      const wing=this.mesh(new THREE.SphereGeometry(1,20,16,0,Math.PI*2,0.4,1.6),this.torso,'skull');
      wing.position.set(side*0.43,-0.91,-0.02); wing.scale.set(0.36,0.23,0.25); wing.rotation.z=side*0.35;
      const arch=this.mesh(boneGeometry,this.torso,'skull'); segment(arch,new THREE.Vector3(side*0.58,-1,0),new THREE.Vector3(0,-1.15,0.18),0.055);
      const pec=this.mesh(muscleGeometry,this.torso,'muscles');pec.position.set(side*0.43,-0.25,0.29);pec.scale.set(0.4,0.16,0.075);
      for(let i=0;i<4;i++) {const ab=this.mesh(muscleGeometry,this.torso,'muscles');ab.position.set(side*0.16,-0.5-i*0.095,0.24);ab.scale.set(0.14,0.06,0.05);}
    }
  }
  mesh(geometry,parent,layer) { const mesh=new THREE.Mesh(geometry);parent.add(mesh);this.parts.push({mesh,layer});return mesh; }
  reset() {
    this.has=false;this.lm=null;this.neck.visible=this.body.visible=false;this.anchors=[];this.depthFilter.reset();
    this.filters.flat().forEach(f=>f.reset());
  }
  update(result,now,aspect,face) {
    const lm=result?.landmarks?.[0], world=result?.worldLandmarks?.[0];
    if(!lm || !world || ![11,12].every(i=>visiblePoint(lm[i]))) { this.has=false;this.lm=null;return; }
    if(now-this.seen>300) this.reset();
    let depth;
    if(face.has) depth=-face.pos.z+(world[11].z+world[12].z-2*world[0].z)*50;
    else {
      const estimates=[];
      for(const [a,b] of [[11,12],[11,23],[12,24],[23,24],[23,25],[24,26]]) {
        if(!visiblePoint(lm[a]) || !visiblePoint(lm[b])) continue;
        const screen=Math.hypot((lm[a].x-lm[b].x)*2*aspect,(lm[a].y-lm[b].y)*2);
        const real=Math.hypot(world[a].x-world[b].x,world[a].y-world[b].y)*100;
        if(screen>0.035 && real>5) estimates.push(this.focal*real/screen);
      }
      estimates.sort((a,b)=>a-b);depth=estimates[estimates.length>>1];
    }
    if(!Number.isFinite(depth)) {this.has=false;return;}
    depth=this.depthFilter.next(THREE.MathUtils.clamp(depth,20,480),now);
    const shoulderZ=(world[11].z+world[12].z)*0.5;
    for(let i=0;i<33;i++) {
      if(!visiblePoint(lm[i])) {this.filters[i].forEach(f=>f.reset());continue;}
      const f=this.filters[i], x=f[0].next(lm[i].x,now),y=f[1].next(lm[i].y,now);
      const z=f[2].next(Math.max(8,depth+(world[i].z-shoulderZ)*100),now);
      this.points[i].set((2*x-1)*aspect*z/this.focal,(1-2*y)*z/this.focal,-z);
    }
    this.has=true;this.seen=now;this.lm=lm;
  }
  apply(settings,materials,headMatrix,meta,face,now) {
    this.anchors=[];
    if(now-this.seen>250) this.has=false;
    this.neck.visible=this.has && face.has && settings.layers.neck;
    this.body.visible=this.has && settings.view==='body';
    for(const layer of ['skull','muscles']) {
      if(!materials[layer])continue;
      if(!this.xrayMaterials[layer]) {
        this.xrayMaterials[layer]=materials[layer].xray.clone();
        this.xrayMaterials[layer].fragmentShader=this.xrayMaterials[layer].fragmentShader.replace('0.018 + 0.982 * pow(f, 3.0)','0.10 + 0.90 * pow(f, 2.2)').replace('vec4(uColor * i * uGain, 0.0)','vec4(uColor * min(i * uGain, 0.85), min(i * uGain, 0.85))');
        this.xrayMaterials[layer].blendSrcAlpha=THREE.OneFactor;this.xrayMaterials[layer].blendDstAlpha=THREE.OneMinusSrcAlphaFactor;
      }
      this.xrayMaterials[layer].uniforms.uGain.value=materials[layer].xray.uniforms.uGain.value*2.2;
    }
    for(const {mesh,layer} of this.parts) {mesh.material=settings.look==='xray'?this.xrayMaterials[layer]:materials[layer]?.solid;mesh.visible=!!settings.layers[layer];}
    if(!this.has) return;
    const P=this.points,valid=(...ids)=>ids.every(i=>visiblePoint(this.lm[i]));
    const shoulders=mid(P[11],P[12]),width=P[11].distanceTo(P[12]);
    if(this.neck.visible) {
      const base=new THREE.Vector3(0,-80,1485).applyMatrix4(headMatrix);
      const end=shoulders.clone().add(new THREE.Vector3(0,width*0.055,-width*0.04));
      const axis=new THREE.Vector3().subVectors(base,end).normalize();
      this.cervical.forEach((m,i)=>{m.position.lerpVectors(base,end,(i+0.5)/7);m.position.z-=Math.sin(i/6*Math.PI)*width*0.02;m.scale.setScalar(width*0.035);m.quaternion.setFromUnitVectors(normal,axis);});
      this.neckMuscles.forEach((m,i)=>{
        const mastoid=new THREE.Vector3(i?55:-55,-98,1500).applyMatrix4(headMatrix);
        fusiform(m,mastoid,mid(shoulders,P[i?11:12],0.32),width*0.037,0.5);
      });
      if(settings.layers.skull) this.anchors.push({name:'Vértebras cervicales',p:mid(base,end)});
      if(settings.layers.muscles) this.anchors.push({name:'Esternocleidomastoideo',p:this.neckMuscles[0].position.clone()});
    }
    if(!this.body.visible) return;
    for(const l of this.limbs) {
      const ok=valid(l.a,l.b);l.bone.visible=ok&&settings.layers.skull;l.muscle.visible=ok&&settings.layers.muscles;
      if(!ok)continue;
      if(l.bone.visible)segment(l.bone,P[l.a],P[l.b],width*l.r);
      if(l.muscle.visible)fusiform(l.muscle,P[l.a],P[l.b],width*l.r*1.65);
      if(settings.layers.skull && [11,13,23,25].includes(l.a))this.anchors.push({name:l.name,p:mid(P[l.a],P[l.b])});
    }
    for(const l of this.paired) {
      l.bone.visible=settings.layers.skull&&valid(l.a,l.b);if(!l.bone.visible)continue;
      const dir=new THREE.Vector3().subVectors(P[l.b],P[l.a]);const offset=new THREE.Vector3().crossVectors(dir,normal).normalize().multiplyScalar(width*0.05);
      segment(l.bone,P[l.a].clone().add(offset),P[l.b].clone().addScaledVector(offset,0.5),width*0.025);
    }
    for(const {i,mesh} of this.joints) {mesh.visible=settings.layers.skull&&valid(i);mesh.position.copy(P[i]);mesh.scale.setScalar(width*([25,26].includes(i)?0.065:0.045));}
    this.torso.visible=valid(11,12,23,24);
    if(this.torso.visible) {
      const hips=mid(P[23],P[24]),axisY=new THREE.Vector3().subVectors(shoulders,hips),length=axisY.length();axisY.normalize();
      const axisX=new THREE.Vector3().subVectors(P[11],P[12]);axisX.addScaledVector(axisY,-axisX.dot(axisY)).normalize();
      const axisZ=new THREE.Vector3().crossVectors(axisX,axisY).normalize();
      this.torso.matrixAutoUpdate=false;
      this.torso.matrix.makeBasis(axisX.multiplyScalar(width*0.5),axisY.multiplyScalar(length),axisZ.multiplyScalar(width*0.65)).setPosition(shoulders);
      this.torso.matrixWorldNeedsUpdate=true;
      if(settings.layers.skull)this.anchors.push({name:'Costillas',p:mid(shoulders,hips,0.3)},{name:'Pelvis',p:hips});
    }
  }
}
