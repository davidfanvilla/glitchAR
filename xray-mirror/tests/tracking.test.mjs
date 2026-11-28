import test from 'node:test';
import assert from 'node:assert/strict';
import { AdaptiveFilter, visiblePoint, matchHands } from '../tracking.js';
import { BodyOverlay } from '../body.js';
import * as THREE from '../lib/three.module.min.js';

test('Adaptive filter reduces stationary jitter while following a deliberate movement',()=>{
  const f=new AdaptiveFilter(2.5,0.12);let raw=[],filtered=[];
  for(let i=0;i<120;i++){const value=10+(i%2?0.15:-0.15);raw.push(value);filtered.push(f.next(value,i*1000/60));}
  const rms=a=>Math.sqrt(a.slice(60).reduce((s,x)=>s+(x-10)**2,0)/60);
  assert.ok(rms(filtered)<rms(raw)*0.3);
  for(let i=120;i<132;i++)f.next(20,i*1000/60);
  assert.ok(f.value>19.7);
});
test('Filter resets after a gap and ignores repeated timestamps',()=>{
  const f=new AdaptiveFilter();f.next(2,0);f.next(8,16);const previous=f.value;
  assert.equal(f.next(20,16),previous);assert.equal(f.next(100,1000),100);
});
test('Time-based filtering is comparable at 30 and 60 fps',()=>{
  const sample=fps=>{const f=new AdaptiveFilter(2,0);f.next(0,0);for(let i=1;i<=fps/2;i++)f.next(1,i*1000/fps);return f.value;};
  assert.ok(Math.abs(sample(30)-sample(60))<0.01);
});
test('Hidden or out-of-frame body landmarks are rejected',()=>{
  assert.equal(visiblePoint({x:0.4,y:0.5,z:0,visibility:0.3}),false);
  assert.equal(visiblePoint({x:0.4,y:1.2,z:0,visibility:0.99}),false);
  assert.equal(visiblePoint({x:0.4,y:0.5,z:0,visibility:0.99}),true);
});
function fixture(){
  const lm=Array.from({length:33},()=>({x:0.5,y:0.5,z:0,visibility:1,presence:1}));
  const world=Array.from({length:33},()=>({x:0,y:0,z:0}));
  for(const [i,x,y] of [[11,0.4,0.25],[12,0.6,0.25],[13,0.3,0.4],[14,0.7,0.4],[15,0.2,0.55],[16,0.8,0.55],[23,0.43,0.55],[24,0.57,0.55],[25,0.43,0.75],[26,0.57,0.75],[27,0.43,0.95],[28,0.57,0.95],[31,0.41,0.97],[32,0.59,0.97]]){lm[i].x=x;lm[i].y=y;world[i]={x:(x-0.5)*2,y:(y-0.5)*2,z:0};}
  return {landmarks:[lm],worldLandmarks:[world]};
}
const mats=Object.fromEntries(['skull','muscles'].map(layer=>[layer,{xray:new THREE.ShaderMaterial({uniforms:{uGain:{value:0.3}},fragmentShader:'0.018 + 0.982 * pow(f, 3.0)'}),solid:new THREE.MeshBasicMaterial()}]));
const settings={layers:{skull:true,muscles:true,neck:true},view:'body',look:'solid'};
test('Body projects to detected joints; occluded limbs disappear independently',()=>{
  const body=new BodyOverlay(new THREE.Scene(),1.6), data=fixture(),face={has:false};
  body.update(data,100,1.5,face);body.apply(settings,mats,new THREE.Matrix4(),null,face,100);
  assert.equal(body.body.visible,true);assert.equal(body.torso.visible,true);
  const p=body.points[11];assert.ok(Math.abs((p.x*1.6/-p.z/1.5+1)/2-data.landmarks[0][11].x)<1e-6);
  data.landmarks[0][13].visibility=0.2;body.update(data,116,1.5,face);body.apply(settings,mats,new THREE.Matrix4(),null,face,116);
  assert.equal(body.limbs[0].bone.visible,false);assert.equal(body.limbs[1].bone.visible,true);
  body.apply(settings,mats,new THREE.Matrix4(),null,face,500);assert.equal(body.body.visible,false);
});
test('Neck requires both a face and shoulders; disabling layers hides meshes',()=>{
  const body=new BodyOverlay(new THREE.Scene(),1.6),face={has:true,pos:new THREE.Vector3(0,0,-70)};
  body.update(fixture(),100,1.5,face);body.apply(settings,mats,new THREE.Matrix4(),null,face,100);assert.equal(body.neck.visible,true);
  body.apply({...settings,layers:{...settings.layers,skull:false}},mats,new THREE.Matrix4(),null,face,100);assert.equal(body.cervical[0].visible,false);
  body.update(null,116,1.5,face);body.apply(settings,mats,new THREE.Matrix4(),null,face,116);assert.equal(body.neck.visible,false);
});

test('Hand identity follows wrists when detector order and handedness change',()=>{
  const slots=[{has:true,uv:[{x:0.25,y:0.5}],label:'Left'},{has:true,uv:[{x:0.75,y:0.5}],label:'Right'}];
  const detected=(x,label)=>({lm:[{x,y:0.5}],label,confidence:0.95});
  assert.deepEqual(matchHands([],slots,1),[]);
  assert.deepEqual(matchHands([detected(0.74,'Left'),detected(0.26,'Right')],slots,1),[1,0]);
  assert.deepEqual(matchHands([detected(0.72,'Left')],slots,1),[1]);
});
