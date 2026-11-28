"use client";
import {useEffect,useRef,useState} from "react";

const architectures = [
  ["dinov2_vitb14","DINOv2 · ViT-B/14"],["dinov2_vits14","DINOv2 · ViT-S/14"],
  ["deit_small_patch16_224","DeiT · Small"],["efficientnet_b0","EfficientNet · B0"],
  ["sota_vit_detector (External pretrained baseline)","External ViT baseline"]
];
export default function Studio(){
  const [mode,setMode]=useState("image"),[file,setFile]=useState(null),[preview,setPreview]=useState("");
  const [model,setModel]=useState(architectures[0][0]),[threshold,setThreshold]=useState(.5),[crop,setCrop]=useState(true),[margin,setMargin]=useState(70),[frames,setFrames]=useState(16);
  const [result,setResult]=useState(null),[busy,setBusy]=useState(false),[error,setError]=useState(""),[online,setOnline]=useState(null),[view,setView]=useState(0),[camera,setCamera]=useState(false);
  const input=useRef(),video=useRef(),stream=useRef(),cameraToken=useRef(0);
  useEffect(()=>{fetch("/api/analysis").then(r=>setOnline(r.ok)).catch(()=>setOnline(false));return ()=>stream.current?.getTracks().forEach(t=>t.stop());},[]);
  useEffect(()=>{if(!file){setPreview("");return;}const url=URL.createObjectURL(file);setPreview(url);return ()=>URL.revokeObjectURL(url);},[file]);
  useEffect(()=>{if(camera && video.current)video.current.srcObject=stream.current;},[camera]);
  const clear=()=>{setError("");setResult(null);setView(0);};
  function stop(){cameraToken.current++;stream.current?.getTracks().forEach(t=>t.stop());stream.current=null;setCamera(false);}
  function choose(f){if(!f||busy)return;clear();if(!f.type.startsWith(mode+"/")){setError("Choose a "+mode+" file.");return;}stop();setFile(f);}
  async function webcam(){const token=++cameraToken.current;try{const s=await navigator.mediaDevices.getUserMedia({video:true});if(token!==cameraToken.current){s.getTracks().forEach(t=>t.stop());return;}stream.current=s;setCamera(true);}catch{setError("Camera unavailable. Check browser camera permissions.");}}
  function capture(){const v=video.current;if(!v?.videoWidth)return;const canvas=document.createElement("canvas");canvas.width=v.videoWidth;canvas.height=v.videoHeight;canvas.getContext("2d").drawImage(v,0,0);canvas.toBlob(b=>b&&choose(new File([b],"camera.png",{type:"image/png"})));}
  async function sample(name){try{const response=await fetch("/"+name+".png");if(!response.ok)throw Error();choose(new File([await response.blob()],name+".png",{type:"image/png"}));}catch{setError("Sample unavailable.");}}
  async function run(){if(!file||busy)return;clear();setBusy(true);try{const data=new FormData();Object.entries({file,mode,model,threshold,crop,margin,frames}).forEach(([k,v])=>data.append(k,v));const response=await fetch("/api/analysis",{method:"POST",body:data});const body=await response.json();if(!response.ok)throw Error(body.error);setResult(body);setOnline(true);}catch(e){setError(e.message);}finally{setBusy(false);}}
  const fake=result?.scores.find(s=>s.label==="Fake")?.confidence;
  const views=mode==="image"?["Face crop","Grad-CAM","Attention"]:["Frame scores","Selected face","Grad-CAM"];
  return <main onPaste={e=>{if(mode==="image"&&e.clipboardData.files[0])choose(e.clipboardData.files[0]);}}>
    <header><b className="brand"><i aria-hidden="true">▥</i> Frame Study</b><span className="connection">{online===null?"Connecting…":online?"Detector connected":"Detector offline"}</span></header>
    <section className="intro"><h1>Media inspection</h1><p>Review facial manipulation in photographs and video.</p></section>
    <fieldset disabled={busy}><nav aria-label="Media type">{["image","video"].map(m=><button key={m} aria-pressed={mode===m} onClick={()=>{if(mode!==m){stop();setMode(m);setFile(null);clear();}}}>{m==="image"?"Photograph":"Video clip"}</button>)}</nav>
    <div className="workspace"><section><div className="sectionhead"><h2>Source media</h2><small>{file?file.name:"Awaiting file"}</small></div>
    <div className="stage" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();choose(e.dataTransfer.files[0]);}}>
    {camera?<video ref={video} autoPlay muted playsInline/>:preview?(mode==="image"?<img src={preview} alt="Source photograph"/>:<video src={preview} controls/>):<div className="drop"><span aria-hidden="true">＋</span><strong>Drop a {mode==="image"?"photograph":"video"} here</strong><button onClick={()=>input.current.click()}>Browse files</button></div>}</div>
    <input hidden ref={input} type="file" accept={mode+"/*"} onChange={e=>{choose(e.target.files[0]);e.target.value="";}}/>
    <div className="tools">{file&&<button onClick={()=>input.current.click()}>Replace file</button>}{mode==="image"&&(camera?<><button onClick={capture}>Capture frame</button><button onClick={stop}>Close camera</button></>:<button onClick={webcam}>Use camera</button>)}{mode==="image"&&<small>Clipboard paste supported</small>}</div>
    {mode==="image"&&<div className="samples"><h3>Study samples</h3>{[["reference","Reference portrait"],["controlled-edit","Controlled edit"]].map(([k,t])=><button key={k} onClick={()=>sample(k)}><img src={"/"+k+".png"} alt=""/>{t}</button>)}</div>}</section>
    <aside><h2>Analysis controls</h2><label>Detection model<select value={model} onChange={e=>{clear();setModel(e.target.value);}}>{architectures.map(([v,n])=><option key={v} value={v}>{n}</option>)}</select></label>
    <label>Review threshold <output>{Number(threshold).toFixed(2)}</output><input type="range" min=".05" max=".95" step=".05" value={threshold} onChange={e=>{clear();setThreshold(+e.target.value);}}/></label>
    {mode==="image"?<><label className="check"><input type="checkbox" checked={crop} onChange={e=>{clear();setCrop(e.target.checked);}}/>Automatically crop face</label><label>Crop margin <output>{margin}%</output><input disabled={!crop} type="range" min="20" max="100" step="5" value={margin} onChange={e=>{clear();setMargin(+e.target.value);}}/></label></>:<label>Frames to sample <output>{frames}</output><input type="range" min="8" max="32" step="4" value={frames} onChange={e=>{clear();setFrames(+e.target.value);}}/></label>}
    <button className="run" disabled={!file||busy||camera} onClick={run}>{busy?"Analyzing media…":"Run analysis"} <span>↗</span></button></aside></div></fieldset>
    {error&&<p role="alert">{error}</p>}
    <section className="findings" aria-live="polite"><div className="sectionhead"><h2>Findings</h2>{fake!=null&&<small>Manipulation score · {fake.toFixed(4)}</small>}</div>
    {result?<><p>{result.summary}</p><small>{result.status}</small>{result.scores.length>0&&<><div className="scores">{result.scores.map(s=><span key={s.label}>{s.label} <b>{(100*s.confidence).toFixed(1)}%</b></span>)}</div><nav aria-label="Evidence views">{views.map((name,i)=><button aria-pressed={i===view} key={name} onClick={()=>setView(i)}>{name}</button>)}</nav>{result.images[view]?<img className="evidence" alt={views[view]} src={result.images[view]}/>:<p>This view is unavailable for this result.</p>}</>}</>:<p>{busy?"Processing the selected media…":"Run an analysis to view scores and visual evidence."}</p>}</section>
  </main>;
}
