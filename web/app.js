const el=id=>document.getElementById(id);
const figures=[
 ["Circuit","quantum_feature_map_circuit","The actual four-qubit feature map used for this run."],
 ["Fidelity matrix","quantum_kernel_heatmap","Training-sample similarities. Each cell is a squared state overlap."],
 ["Classification errors","confusion_matrices_comparison","Rows are recorded diagnoses; columns are model predictions."],
 ["Accuracy","accuracy_benchmark","Training and held-out accuracy for both classifiers."]
];
let data,base,selected=1;
function chart(i){selected=i;const [name,file,caption]=figures[i];el("chart").src=el("open").href=base+"/"+file+".png";el("chart").alt=name;el("caption").textContent=caption+" Select the figure to open full size.";[...el("tabs").children].forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));}
figures.forEach(([name],i)=>{const b=document.createElement("button");b.textContent=name;b.onclick=()=>chart(i);el("tabs").append(b)});
function ledger(){if(!data)return;const names=["Malignant","Benign"];el("rows").replaceChildren();data.test_truth.forEach((y,i)=>{const q=data.quantum_test_predictions[i],c=data.classical_test_predictions[i];if(el("errors").checked&&q===y&&c===y)return;const row=el("rows").insertRow();[data.test_ids[i],names[y],names[q],names[c]].forEach((s,j)=>{const cell=row.insertCell();cell.textContent=s;if((j===2&&q!==y)||(j===3&&c!==y))cell.className="miss"})})}
const archive=document.createElement("button");
archive.textContent="Explore saved results";el("run").after(archive);
const sample=document.createElement("section");
sample.innerHTML='<small>HELD-OUT CASE EXPLORER</small><h2>Follow one sample</h2><p>The Wisconsin Diagnostic Breast Cancer dataset contains numerical measurements derived from microscope images of fine-needle aspirates. The model uses these measurements. The dataset loader supplies no matching X-rays or photographs. <a href="https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic" target="_blank" rel="noopener">Dataset source ↗</a></p><label>Test sample <select id="case"></select></label> <button id="disagree">Find a disagreement</button><div id="trace"></div>';
el("predictions").before(sample);
function showCase(){
  const i=Number(el("case").value),t=data.sample_trace,n=["Malignant","Benign"];
  const text=(v)=>v.map(x=>x.toFixed(3)).join(" · ");
  const features=t.feature_names.map((name,j)=>'<tr><td>'+name+'</td><td>'+t.measurements[i][j]+'</td><td>'+t.standardized[i][j].toFixed(2)+'</td></tr>').join("");
  const bars=t.standardized[i].slice(0,10).map((z,j)=>'<label>'+t.feature_names[j]+' <meter min="-4" max="4" value="'+z+'"></meter> '+z.toFixed(2)+'</label>').join("<br>");
  el("trace").innerHTML='<h3>Measurement profile</h3><p>First ten features in training standard deviations. Bars span −4 to +4; labels give actual values.</p>'+bars+'<details><summary>Inspect all 30 original measurements</summary><table><tr><th>Feature</th><th>Raw value</th><th>Standard deviations</th></tr>'+features+'</table></details><div class="steps"><article><small>FOUR PCA SCORES</small><p>'+text(t.pca[i])+'</p><small>CIRCUIT ANGLES · RADIANS</small><p>'+text(t.angles[i])+'</p></article><article><small>FIDELITIES</small><p>'+text(t.first_training_fidelities[i])+'</p>Compared with training rows '+data.train_ids.slice(0,3).join(", ")+'.</article><article><small>PREDICTIONS</small><p>QSVM: '+n[data.quantum_test_predictions[i]]+'<br>RBF: '+n[data.classical_test_predictions[i]]+'</p><details><summary>Reveal recorded diagnosis</summary>'+n[data.test_truth[i]]+'</details></article></div>';
}
el("case").onchange=showCase;
const liveDemos=new Map();
const comparison=document.createElement("article");
el("details").after(comparison);
function compareDemo(profile,run){
  if(!["wide","demo"].includes(profile))return;
  liveDemos.set(profile,run);
  comparison.hidden=false;
  if(liveDemos.size===1){
    const next=profile==="wide"?"demo":"wide";
    const button=document.createElement("button");
    button.textContent=next==="demo"?"Run revised encoding on these cases":"Run wide encoding on these cases";
    button.onclick=()=>{el("profile").value=next;load(true)};
    comparison.replaceChildren(button);
    return;
  }
  const wide=liveDemos.get("wide"),revised=liveDemos.get("demo");
  if(["train_ids","test_ids","test_truth"].some(k=>JSON.stringify(wide[k])!==JSON.stringify(revised[k]))){
    comparison.textContent="These runs used different cases and cannot be paired.";return;
  }
  const changed=wide.test_ids.flatMap((id,i)=>wide.quantum_test_predictions[i]!==revised.quantum_test_predictions[i]?[id]:[]);
  comparison.innerHTML='<small>PAIRED LIVE RUNS</small><h3>Same cases, different angles</h3><table><thead><tr><th>Encoding</th><th>QSVM correct</th><th>Malignant detected</th><th>RBF correct</th></tr></thead><tbody></tbody></table><p></p>';
  for(const [label,result] of [["Wide",wide],["Revised",revised]]){
    const row=comparison.querySelector("tbody").insertRow();
    const count=pred=>pred.filter((v,i)=>v===result.test_truth[i]).length+" / "+result.n_test;
    for(const value of [label,count(result.quantum_test_predictions),result.quantum_svm.confusion_matrix[0][0]+" / "+result.test_truth.filter(y=>y===0).length,count(result.classical_test_predictions)]) row.insertCell().textContent=value;
  }
  comparison.querySelector("p").textContent="QSVM predictions changed on "+changed.length+" cases. Dataset rows: "+(changed.join(", ")||"none")+".";
}
function reset(){
  comparison.hidden=true;comparison.replaceChildren();
  data=base=null;el("scores").replaceChildren();el("rows").replaceChildren();el("details").textContent="";
  el("chart").removeAttribute("src");el("json").removeAttribute("href");el("open").removeAttribute("href");el("trace").replaceChildren();
  [sample,el("figures"),el("predictions"),conclusion].forEach(x=>x.hidden=true);
  el("status").textContent="Ready · no results loaded";
  if(slide>=0)showSlide(Math.min(slide,2));
}
async function load(live){
  reset();const start=performance.now();const profile=el("profile").value;
  el("run").disabled=archive.disabled=el("profile").disabled=true;
  const timer=setInterval(()=>{if(live)el("status").textContent="Pipeline running · "+Math.floor((performance.now()-start)/1000)+" s elapsed"},250);
  try{
    el("status").textContent=live?"Starting Python pipeline…":"Opening saved run…";
    if(live){const res=await fetch("/run/"+profile,{method:"POST"});if(!res.ok)throw Error("Pipeline failed ("+res.status+")")}
    const path="/data/"+(live?"live":"recorded")+"/"+profile;
    const res=await fetch(path);if(!res.ok)throw Error("Results unavailable");
    data=await res.json();base=path;el("json").href=path;
    for(const [label,value] of [["Quantum test accuracy",(100*data.quantum_svm.test_accuracy).toFixed(2)+"%"],["Classical test accuracy",(100*data.classical_rbf_svm.test_accuracy).toFixed(2)+"%"],["Quantum malignant recall",data.quantum_svm.confusion_matrix[0][0]+" / "+data.quantum_svm.confusion_matrix[0].reduce((a,b)=>a+b)]]){const a=document.createElement("article"),v=document.createElement("strong");a.textContent=label;v.textContent=value;a.append(v);el("scores").append(a)}
    el("details").textContent=data.n_train+" training · "+data.n_test+" held out · seed "+data.seed+" · training angles "+data.train_angle_interval.map(x=>x.toFixed(3)).join(" to ")+" rad.";
    [el("figures"),el("predictions"),conclusion].forEach(x=>x.hidden=false);chart(selected);ledger();
    if(data.sample_trace){sample.hidden=false;el("case").replaceChildren(...data.test_ids.map((id,i)=>new Option("Row "+id,i)));const d=data.quantum_test_predictions.findIndex((v,i)=>v!==data.classical_test_predictions[i]);el("disagree").disabled=d<0;el("disagree").textContent=d<0?"Models agree on every test case":"Find a disagreement";el("disagree").onclick=()=>{el("case").value=d;showCase()};showCase()}
    el("status").textContent=live?"Completed "+new Date().toLocaleTimeString()+" · "+((performance.now()-start)/1000).toFixed(1)+" s elapsed":"Saved verification run · use Run pipeline for case traces";
    if(live)compareDemo(profile,data);
    if(slide>=0)showSlide(slide);
  }catch(e){reset();el("status").textContent=e.message}finally{clearInterval(timer);el("run").disabled=archive.disabled=el("profile").disabled=false}
}
el("profile").onchange=reset;el("run").onclick=()=>load(true);archive.onclick=()=>load(false);el("errors").onchange=ledger;

const conclusion=document.createElement("section");
conclusion.innerHTML='<small>WHAT WE LEARNED · FOLLOW-UP STUDY</small><h2>The encoding mattered.</h2><div class="steps"><article><strong>446 / 469</strong>Revised QSVM correct outside the original demo, versus 454 for the matched classical RBF.</article><article><strong>1 case</strong>Removing all pairwise gates changed one prediction on the primary narrow-range comparison.</article><article><strong>100 rows</strong>Every demo row recurred in the original full test. We excluded those rows in the five-fold follow-up.</article></div><p>These are results on one public dataset with exact CPU simulation. External clinical validation remains open.</p>';
document.querySelector("main").append(conclusion);
const controls=document.createElement("aside");
controls.id="slidebar";
controls.innerHTML='<button id="prev">← Back</button><span id="position" aria-live="polite"></span><button id="next">Next →</button><button id="exit">Exit</button>';
document.body.append(controls);
let slide=-1,priorScroll=0;
function showSlide(n){
  const slides=[...document.querySelectorAll("main > section:not([hidden])")];
  slide=Math.min(slides.length-1,Math.max(0,n));
  slides.forEach((s,i)=>s.classList.toggle("current",i===slide));
  el("position").textContent=(slide+1)+" / "+slides.length;
  el("prev").disabled=slide===0;el("next").disabled=slide===slides.length-1;
  window.scrollTo({top:0,behavior:"instant"});
}
el("present").onclick=()=>{priorScroll=scrollY;document.body.classList.add("presenting");showSlide(0);el("next").focus()};
el("prev").onclick=()=>showSlide(slide-1);el("next").onclick=()=>showSlide(slide+1);
el("exit").onclick=()=>{slide=-1;document.body.classList.remove("presenting");window.scrollTo({top:priorScroll,behavior:"instant"});el("present").focus({preventScroll:true})};
document.querySelector(".cta").addEventListener("click",e=>{if(slide>=0){e.preventDefault();showSlide(2)}});
document.addEventListener("keydown",e=>{if(slide<0)return;if(e.key==="Escape"){el("exit").click();return}if(e.target.matches("select,input"))return;if(["ArrowLeft","ArrowRight"].includes(e.key)){e.preventDefault();showSlide(slide+(e.key==="ArrowRight"?1:-1))}});

// Decorative phase ribbons. All measured figures come from the Python run.
const field=el("field"),ctx=field.getContext("2d"),motion=matchMedia("(prefers-reduced-motion: reduce)");
let frame,last=-100;
function draw(time){
  if(time-last>=45||motion.matches){
    last=time;const w=field.width,h=field.height;ctx.clearRect(0,0,w,h);
    for(let j=0;j<48;j++){
      ctx.beginPath();
      for(let x=-8;x<=w+8;x+=8){
        const t=x/w,phase=time*.00018;
        const y=h*(.45+.14*Math.sin(6*t+phase+j*.045)+.19*Math.sin(3*t-phase*.65)+j*.005);
        if(x===-8)ctx.moveTo(x,y);else ctx.lineTo(x,y);
      }
      ctx.strokeStyle="rgba("+[90+j,135+j,244,.19+j*.002].join(",")+")";ctx.stroke();
    }
  }
  if(!motion.matches&&!document.hidden)frame=requestAnimationFrame(draw);
}
function resetField(){cancelAnimationFrame(frame);field.width=innerWidth;field.height=innerHeight;last=-100;if(!document.hidden&&ctx)draw(0)}
addEventListener("resize",resetField);motion.addEventListener("change",resetField);document.addEventListener("visibilitychange",resetField);resetField();reset();
