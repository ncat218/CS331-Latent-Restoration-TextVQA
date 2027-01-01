"use strict";
const el = id => document.getElementById(id);
const fmt = n => n.toFixed(2).replace(".", ",");
const specs = {
  blur: {name:"ROI Enhancer", source:"NB14 · Blur r=2", ids:[34803,35363,34603],
    path:"Ảnh gốc → Blur r=2 → ROI đã khóa → Toàn cảnh + crop → Raw / ROI Enhancer"},
  lr4: {name:"S1b", source:"11305 · LR4 val_inner", ids:[13228,1853,7260,1852],
    path:"Ảnh gốc → Bicubic giảm 4× rồi phóng lại → Toàn cảnh → Qwen gốc / S1b"}
};
let branch, selected;
const change = r => Math.sign(r.enh[1] - r.raw[1]);
const label = r => ({1:"Tăng", "-1":"Giảm", 0:"Không đổi"})[change(r)];
function add(parent, tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
for (const [key, rows] of Object.entries(cohorts)) {
  const avg = arm => rows.reduce((sum,r) => sum+r[arm][1],0)*100/rows.length;
  const a = avg("raw"), b = avg("enh"), card = el(key);
  add(card,"small",specs[key].source+" · "+specs[key].name);
  add(card,"span",rows.length.toLocaleString("vi")+" câu · "+new Set(rows.map(r=>r.img)).size.toLocaleString("vi")+" ảnh");
  add(card,"strong",fmt(a)+"% → "+fmt(b)+"%");
  add(card,"b","+"+fmt(b-a)+" điểm phần trăm");
  for (const [title,value] of [["Raw",a],[specs[key].name,b]]) {
    const bar = add(card,"meter","");
    bar.max=100;
    bar.value=value;
    bar.setAttribute("aria-label",title);
  }
  card.onclick=()=>activate(key);
}
function activate(key) {
  branch=key;
  const spec=specs[key];
  for (const id in specs) el(id).setAttribute("aria-pressed",String(id===key));
  el("heading").textContent="Raw vs. "+spec.name;
  el("source").textContent=spec.source;
  el("process").textContent=spec.path;
  el("examples").replaceChildren();
  for(const id of spec.ids) {
    const row=cohorts[key].find(r=>r.id===id);
    add(el("examples"),"button","Q"+id+" · "+label(row)).onclick=()=>preset(id);
  }
  preset(spec.ids[0]);
}
function preset(id) {
  el("filter").value="all";
  el("search").value="";
  populate(id);
}
function populate(id) {
  const term=el("search").value.trim().toLowerCase();
  const filter=el("filter").value;
  const rows=cohorts[branch].filter(r=>
    (filter==="all" || change(r)===Number(filter)) &&
    ("q"+r.id+" "+r.q+" "+r.img).toLowerCase().includes(term));
  const menu=el("cases");
  menu.replaceChildren(...rows.map(r=>new Option("Q"+r.id+" · "+r.q,r.id)));
  if(id) menu.value=id;
  choose();
}
function choose() {
  selected=cohorts[branch].find(r=>r.id===Number(el("cases").value));
  el("play").disabled=!selected;
  el("result").hidden=true;
  el("meta").textContent=selected?"Q"+selected.id+" · "+selected.img+" · "+label(selected):"Không tìm thấy mẫu phù hợp.";
  el("question").textContent=selected?.q || "";
  Array.from(el("examples").children).forEach((btn,i)=>
    btn.setAttribute("aria-pressed",String(specs[branch].ids[i]===selected?.id)));
}
function illustration(row) {
  const view=el("figure");
  view.className="";
  view.replaceChildren();
  if(row.id===specs[branch].ids[0]) {
    view.className=branch;
    const img=add(view,"img","");
    img.alt="Ảnh gốc và ảnh suy giảm trong báo cáo · Q"+row.id;
    img.src="demo_"+branch+".png";
    return;
  }
  const label=add(view,"label","Xem ảnh gốc từ TextVQA trên máy · "+row.img+".jpg ");
  const file=add(label,"input","");
  file.type="file";
  file.accept="image/jpeg,image/png";
  const note=add(view,"p","");
  const canvas=add(view,"canvas","");
  canvas.hidden=true;
  file.onchange=async()=>{
    const f=file.files[0];
    canvas.hidden=true;
    if(!f || f.name.split(".")[0]!==row.img) {
      note.textContent="Hãy chọn đúng mã ảnh "+row.img;
      return;
    }
    try {
      const img=await createImageBitmap(f);
      canvas.width=img.width;
      canvas.height=img.height;
      const ctx=canvas.getContext("2d");
      ctx.drawImage(img,0,0);
      if(row.box) {
        const [x,y,x2,y2]=row.box;
        ctx.lineWidth=3;
        ctx.strokeStyle="#ffac36";
        ctx.strokeRect(x,y,x2-x,y2-y);
      }
      img.close();
      note.textContent=row.box?"Ảnh gốc và ROI lưu trong manifest":"Ảnh gốc";
      canvas.hidden=false;
    } catch {note.textContent="Không đọc được ảnh.";}
  };
}
el("play").onclick=()=>{
  illustration(selected);
  el("answers").replaceChildren();
  for(const [key,name] of [["raw","Raw"],["enh",specs[branch].name]]) {
    const card=add(el("answers"),"article","");
    add(card,"small",name);
    add(card,"strong",selected[key][0] || "(trống)");
    add(card,"b","TextVQA · "+fmt(selected[key][1])+" / 1");
  }
  el("reference").textContent="Đáp án tham chiếu phổ biến nhất · "+selected.ref;
  el("result").hidden=false;
  el("play").scrollIntoView({block:"start"});
};
el("cases").onchange=choose;
el("filter").onchange=el("search").oninput=()=>populate();
activate("blur");
