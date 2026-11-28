// Classic worker: MediaPipe's bundled WASM loader uses importScripts.
let face, hands, body, vision, fileset, delegate;
let bodyLoading = false, bodyFailed = false, lastBody = -Infinity;
const here = path => new URL(path, self.location.href).href;
async function createTrackers(want) {
  vision = await import('./lib/vision_bundle.mjs');
  fileset = {wasmLoaderPath:here('./lib/vision_wasm_internal.js'),wasmBinaryPath:here('./lib/vision_wasm_internal.wasm')};
  async function make(d) {
    try {
      face = await vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions:{modelAssetPath:here('./assets/face_landmarker.task'),delegate:d},
        runningMode:'VIDEO',numFaces:1,outputFacialTransformationMatrixes:true,outputFaceBlendshapes:true,
        minFaceDetectionConfidence:0.6,minFacePresenceConfidence:0.6,minTrackingConfidence:0.65
      });
      hands = await vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions:{modelAssetPath:here('./assets/hand_landmarker.task'),delegate:d},
        runningMode:'VIDEO',numHands:2,minTrackingConfidence:0.6
      });
      delegate=d;
    } catch(e) {face?.close();hands?.close();face=hands=null;throw e;}
  }
  try {await make(want);} catch(e) {if(want==='CPU')throw e;await make('CPU');}
}
async function loadBody() {
  if(body || bodyLoading || bodyFailed)return;
  bodyLoading=true;self.postMessage({type:'body-status',status:'loading'});
  const options = d => ({
    baseOptions:{modelAssetPath:'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task',delegate:d},
    runningMode:'VIDEO',numPoses:1,minPoseDetectionConfidence:0.6,minPosePresenceConfidence:0.6,minTrackingConfidence:0.65
  });
  try {
    try {body=await vision.PoseLandmarker.createFromOptions(fileset,options(delegate));}
    catch(e) {if(delegate==='CPU')throw e;body=await vision.PoseLandmarker.createFromOptions(fileset,options('CPU'));}
    self.postMessage({type:'body-status',status:'ready'});
  } catch(e) {bodyFailed=true;self.postMessage({type:'body-status',status:'error'});}
  finally {bodyLoading=false;}
}
self.onmessage = async ({data}) => {
  if(data.type==='init') {
    try {await createTrackers(data.delegate);self.postMessage({type:'ready',delegate});}
    catch(e){self.postMessage({type:'init-error',message:String(e)});}
  } else if(data.type==='retry-body') {bodyFailed=false;void loadBody();}
  else if(data.type==='frame') {
    const start=performance.now();let fr=null,hr=null,pr;
    try {
      fr=face.detectForVideo(data.image,data.ts);
      if(data.hands)hr=hands.detectForVideo(data.image,data.ts);
      if(data.body) {
        if(!body)void loadBody();
        else if(data.ts-lastBody>=60) {pr=body.detectForVideo(data.image,data.ts);lastBody=data.ts;}
      }
      self.postMessage({type:'result',fr,hr,pr,ts:data.ts,epoch:data.epoch,image:data.image,ms:performance.now()-start},[data.image]);
    } catch(e) {
      self.postMessage({type:'frame-error',message:String(e),epoch:data.epoch,image:data.image},[data.image]);
    }
  }
};
