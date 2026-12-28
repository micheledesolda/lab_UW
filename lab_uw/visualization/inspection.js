const $ = id => document.getElementById(id);
let project;
let overview;
let record;
let request = 0;
let target = "a";

async function read(path, query = {}, method = "GET") {
    const response = await fetch(path + "?" + new URLSearchParams({version: parent.inventory.version, source: $("source").value, ...query}), {method});
    if (!response.ok) {
        const message=await response.text();
        if (message.startsWith("Sorgente o configurazione cambiata")) {
            profiles.delete(profileKey());
            clearPlots();
            previews.clear();
            await acquire();
            throw new Error("Dati aggiornati. Verificare i parametri prima di esportare.");
        }
        throw new Error(message);
    }
    return response.json();
}

function usePair(view=$("view").value) {
    return $("second").checked || ["compare","diff","sdiff","dspec"].includes(view);
}

function setTarget(index) {
    target = index && usePair() ? "b" : "a";
    $("aBtn").classList.toggle("active", !index);
    $("bBtn").classList.toggle("active", !!index);
    refresh();
}

function step(index, delta) {
    $("follow").checked=false;
    const input = $(index ? "b" : "a");
    input.value = Number(input.value) + delta;
    setTarget(index);
}

function swap() {
    $("follow").checked=false;
    [$("a").value, $("b").value] = [$("b").value, $("a").value];
    refresh();
}

function domain() {
    return overview.emission_s ? [overview.emission_s[0], overview.emission_s.at(-1)]
        : [0, Math.max(1, overview.count - 1)];
}

function recordTime(index) {
    const [start, stop] = domain();
    return start + index * (stop-start) / Math.max(1,overview.count-1);
}

const val = id => Number($(id).value);
function cursor(a){
const N = Math.max(2,overview.count);
let {g,l,r,t,b}=a;let x=i=>l+(r-l)*i/(N-1);
g.fillStyle="#c7d4df55";g.fillRect(l,t,x(val("lo"))-l,b-t);g.fillRect(x(val("hi")),t,r-x(val("hi")),b-t);
for(let [k,c] of [["a","#31669c"],["b","#ce7133"]]){
if(k==="b"&&!usePair())continue;
g.strokeStyle=c;g.lineWidth=1.7;g.beginPath();g.moveTo(x(val(k)),t);g.lineTo(x(val(k)),b);g.stroke();
g.fillStyle=c;g.font="bold 11px system-ui";g.fillText(k.toUpperCase(),x(val(k))-3,t+18)
}
}
function drawStress() {
    const chart = base("stress");
    if (!chart || !overview.stress?.length) return;
    const valid = overview.stress.filter(([, value]) => Number.isFinite(value));
    if (!valid.length) return;
    const values = valid.map(([, value]) => value);
    const lo = Math.min(...values), hi = Math.max(...values);
    const [start, stop] = domain();
    axes(chart, start, stop, lo, hi, "s");
    chart.g.beginPath();
    for (const [time, value] of valid) {
        const x = chart.l + (chart.r - chart.l) * (time - start) / (stop - start || 1);
        const y = chart.b - (chart.b - chart.t) * (value - lo) / (hi - lo || 1);
        chart.g.lineTo(x, y);
    }
    chart.g.strokeStyle = "#31669c";
    chart.g.stroke();
    cursor(chart);
}

function drawMap() {
    const chart = base("bscan");
    if (!chart) return;
    const key = [chart.w,chart.h,devicePixelRatio].join("/");
    if (overview.bitmapKey === key) {
        chart.g.drawImage(overview.bitmap, 0, 0, chart.w, chart.h);
        cursor(chart);
        return;
    }
    const rows = overview.map;
    const samples = rows[0].length;
    const peak = rows.reduce((max, row) => Math.max(max, ...row.map(Math.abs)), 1);
    const width = (chart.r - chart.l) / rows.length;
    const height = (chart.b - chart.t) / samples;
    rows.forEach((row, i) => row.forEach((value, j) => {
        const strength = Math.min(1, Math.abs(value / peak));
        chart.g.fillStyle = value >= 0
            ? `rgba(153,36,54,${strength})` : `rgba(34,84,133,${strength})`;
        chart.g.fillRect(chart.l + i * width, chart.b - (j + 1) * height, width + 1, height + 1);
    }));
    axes(chart, ...domain(), ...overview.time_us, overview.emission_s ? "s" : "record");
    const bitmap = document.createElement("canvas");
    bitmap.width = $("bscan").width;
    bitmap.height = $("bscan").height;
    bitmap.getContext("2d").drawImage($("bscan"),0,0);
    overview.bitmapKey = key;
    overview.bitmap = bitmap;
    cursor(chart);
}

function draw(){
    if (!overview) return;
    drawStress();
    drawMap();
}
function describe() {
    const row = record.association;
    const clock = overview.diagnostics;
    const channel = $("ch").value;
    const details = [project.source.split("/").at(-1), channel, project.status];
    if (clock) {
        if(clock.prf_hz) details.push("PRF " + clock.prf_hz + " Hz");
        details.push(
            `trigger ${clock.trigger_brackets_s[1].toFixed(3)} / ${clock.trigger_brackets_s[3].toFixed(3)} s`,
            `scala ${clock.clock_scale.toFixed(7)}`,
            `nominale ${row.nominal_time_s.toFixed(3)} s · emissione ${row.uw_time_s.toFixed(6)} s`,
            `offset ${(row.emission_offset_s * 1000).toFixed(3)} ms · limite campionamento trigger ${(1000 * row.trigger_sampling_bound_s).toFixed(1)} ms`,
            row.Index === null ? "Riga meccanica non associata"
                : `riga ${row.Index} · scarto ${(1000 * row.match_error_s).toFixed(1)} ms · lt_ec ${row.lt_ec_mm ?? "—"} mm · rgt_lt ${row.rgt_lt_mm ?? "—"} mm`,
        );
    }
    $("pairInfo").textContent = details.join(" · ");

}

function base(id){
let c=$(id);if(!c.clientWidth)return null;
let w=c.clientWidth,h=c.clientHeight,d=devicePixelRatio||1;
c.width=w*d;c.height=h*d;let g=c.getContext("2d");g.scale(d,d);
return {g,w,h,l:45,r:w-12,t:6,b:h-23}
}
function axes(a,x0,x1,y0,y1,unit){
let {g,l,r,t,b}=a;
g.font="10px system-ui";g.lineWidth=1;g.fillStyle="#728897";g.strokeStyle="#e1e9ee";
for(let j=0;j<=4;j++){let y=t+(b-t)*j/4;g.beginPath();g.moveTo(l,y);g.lineTo(r,y);g.stroke();g.textAlign="right";g.fillText((y1-(y1-y0)*j/4).toFixed(1),l-6,y+3)}
for(let j=0;j<=8;j++){let x=l+(r-l)*j/8;g.beginPath();g.moveTo(x,t);g.lineTo(x,b);g.stroke();g.textAlign="center";g.fillText((x0+(x1-x0)*j/8).toFixed(1),x,b+15)}
g.textAlign="right";g.fillText(unit,a.w-1,a.h-1)
}
function clearPlots() {
    ++request;
    clearFigure();
    overview = record = null;
    $("pairInfo").textContent = $("summary").textContent = $("caption").textContent = "";
    for (const id of ["stress", "bscan"]) base(id);
}

async function acquire() {
    clearPlots();
    $("ch").replaceChildren();
    if (!$("source").value) return;
    $("source").disabled = true;
    $("summary").textContent = "Indicizzazione…";
    try {
        project = await read("/open", {}, "POST");
        $("ch").replaceChildren(...project.channels.map(name => new Option(name, name)));
        await openChannel();
    } finally {
        $("source").disabled = false;
    }
}

const fields = {
    freq_min:"Lower cutoff [MHz]", freq_max:"Upper cutoff [MHz]", filter_order:"Butterworth order",
    start:"Direct start [µs]", end:"Direct end [µs]", spectrum_max_mhz:"Spectrum limit [MHz]",
    spectral_remove_mean:"Remove mean", spectral_taper_fraction:"Taper fraction",
    spectral_zero_padding_factor:"Zero padding factor",show_phase_spectrum:"Raw phase",
    show_filter_response:"Filter response",number_of_overlay_waveforms:"Overlay count"
};
const maps = ["ampmap","specmap","dist","changes","amplitude_changes","change_spectra"];
const fft = ["specmap","dist","spectra","compare","sdiff","dspec","amplitude_changes","change_spectra"];
const profiles = parent.inspectionSettings;
const previews = new Map();
let displayed, picking, picks = [];
function profileKey(){return JSON.stringify([project.source,$("ch").value,project.defaults]);}
function settings(){
    const defaults = project.defaults;
    $("preset").textContent=(project.source.startsWith("DDS/")?"local.json":"default.json")+
        " · editable preset, verify for this acquisition";
    const window = defaults.windows_us[$("ch").value.toLowerCase()] || [null,null];
    const values = profiles.get(profileKey()) || {...defaults,start:window[0],end:window[1]};
    $("settings").replaceChildren();
    for(const [id,title] of Object.entries(fields)){
        const label=document.createElement("label"), input=document.createElement("input");
        label.textContent=title;
        input.id=id;
        if(typeof values[id]==="boolean"){input.type="checkbox";input.checked=values[id];}
        else {input.type="number";input.step="any";input.value=values[id]??"";}
        input.onchange=()=>{ profiles.set(profileKey(),options());refresh(); };
        label.append(input);
        $("settings").append(label);
    }
}
function options(){
    return Object.fromEntries(Object.keys(fields).map(id=>[id,$(id).type==="checkbox"?$(id).checked:$(id).value===""?null:val(id)]));
}
function parameters(view){
    const multi=maps.includes(view)||view==="overlay";
    const opts=options();
    const controls={freq_min:opts.freq_min,freq_max:opts.freq_max,filter_order:opts.filter_order};
    if(view!=="full" || (opts.start!==null && opts.end!==null))controls.window=[opts.start,opts.end];
    if(!multi)controls.norm=$("norm").checked;
    if(fft.includes(view))for(const id of Object.keys(opts)){
        if(id.startsWith("spectr"))controls[id]=opts[id];
    }
    if(view==="spectra")controls.show_phase_spectrum=opts.show_phase_spectrum;
    if(["compare","spectra"].includes(view))controls.show_filter_response=opts.show_filter_response;
    if(view==="overlay")controls.number_of_overlay_waveforms=opts.number_of_overlay_waveforms;
    return {view,channel:$("ch").value,controls:JSON.stringify(controls),
        second:!multi&&usePair(view)?1:0,a:multi?0:val("a"),b:multi||!usePair(view)?0:val("b"),lo:multi?val("lo"):0,hi:multi?val("hi"):0,
        width:$("mainFigure").clientWidth||900};
}
function clearFigure(){
    displayed=null;
    picking=false;
    $("product").hidden=true;
    $("product").removeAttribute("src");
    document.querySelectorAll(".pick").forEach(el=>el.remove());
    picks=[];$("picks").textContent="";
}
function limits(changed){
    const paired=usePair();
    $("second").disabled=["compare","diff","sdiff","dspec"].includes($("view").value);
    for(const id of ["swap","bControls","bLabel"])$(id).hidden=!paired;
    $("follow").disabled=!paired;
    if(!paired){
        target="a";
        $("aBtn").classList.add("active");
        $("bBtn").classList.remove("active");
    }
    if(val("lo")>val("hi")){
        $(changed==="lo"?"hi":"lo").value=$(changed).value;
    }
    const interval=$("scope").value==="interval";
    for(const id of ["a","b"]){
        $(id).min=interval?val("lo"):0;
        $(id).max=interval?val("hi"):overview.count-1;
        $(id).value=Math.min(+$(id).max,Math.max(+$(id).min,Math.trunc(val(id))));
    }
    if(paired&&$("follow").checked)$("b").value=Math.max(+$("b").min,val("a")-1);
    $("loV").textContent=val("lo");$("hiV").textContent=val("hi");
    $("hint").textContent="Click a plot to place "+target.toUpperCase();
    $("norm").disabled=maps.includes($("view").value)||$("view").value==="overlay";
}
async function refresh(changed){
    if(!overview)return;
    const ticket=++request;
    limits(changed);
    draw();
    const args=parameters($("view").value);
    const key=JSON.stringify(args);
    const same=displayed?.key===key;
    if(!same){clearFigure();$("caption").textContent="Elaborazione…";}
    const result=await read("/record",{channel:args.channel,id:val(target),cut:$("snrCut").value});
    if(ticket!==request)return;
    $("summary").textContent=overview.count+" tracce";
    record=result;describe();
    $("snrInfo").textContent=result.snr===undefined?"Enter cutoff for peak ratio":target.toUpperCase()+" · Peak ratio "+(result.snr??"undefined");
    if(same)return;
    let figure;
    try {
        figure=previews.get(key)||await read("/product",args);
    } catch (error) {
        if(ticket===request)$("caption").textContent=error.message;
        return;
    }
    if(ticket!==request)return;
    if(previews.size>=12)previews.delete(previews.keys().next().value);
    previews.set(key,figure);
    displayed={args,key,box:figure.box};
    $("product").src="data:image/png;base64,"+figure.data;
    $("product").hidden=false;
    $("caption").textContent=$("view").selectedOptions[0].textContent+" · "+
        (JSON.parse(args.controls).norm?"Independent peak normalization before FFT and subtraction":"Original scale")+
        (args.view==="full"?"":" · "+val("start")+"–"+val("end")+" µs");
}
async function openChannel(){
    clearPlots();previews.clear();settings();
    const ticket=++request;
    const result=await read("/overview",{width:$("bscan").clientWidth-57,height:$("bscan").clientHeight-29,channel:$("ch").value});
    if(ticket!==request)return;
    overview=result;
    $("summary").textContent=overview.count+" tracce";
    $("stress").parentElement.hidden=!overview.stress?.length;
    $("axisLabel").textContent=overview.emission_s?"Tempo sperimentale [s]":"Indice della traccia";
    for(const id of ["a","b","lo","hi"]){
        $(id).min=0;$(id).max=overview.count-1;
        $(id).value=id==="hi"?overview.count-1:id==="b"?Math.min(1,overview.count-1):0;
    }
    if(!$("start").value||!$("end").value){
        $("view").value="full";
        $("preset").textContent+=" · enter the direct window before using direct products";
    }
    await refresh();
}
function saveFile(href,name){
    const link=document.createElement("a");
    link.href=href;link.download=name;link.click();
}
async function download(){
    if(!displayed){$("exportStatus").textContent="Wait for a valid figure before export.";return;}
    const [batch,format,dpi,raster,width]=$("export").querySelectorAll("select");
    const [labels,legend,title]=$("export").querySelectorAll("input[type=checkbox]");
    const style={format:["pdf","png","svg"][format.selectedIndex],dpi:+dpi.value,raster:+raster.value,
        mm:[85,180,+$("mm").value][width.selectedIndex],labels:labels.checked,legend:legend.checked,title:title.checked};
    const views=[[displayed.args.view],Array.from($("view").options,o=>o.value),["full","direct","spectra"]][batch.selectedIndex];
    $("save").disabled=true;
    try{
        for(const view of views){
            $("exportStatus").textContent=view+"…";
            const query=batch.selectedIndex?parameters(view):displayed.args;
            const data=await read("/product",{...query,export:JSON.stringify(style)});
            saveFile("data:application/octet-stream;base64,"+data.data,
                project.source.split("/").pop()+"-"+query.channel+"-"+view+"."+data.format);
        }
        $("exportStatus").textContent="";$("export").close();
    }catch(error){$("exportStatus").textContent=error.message;}
    finally{$("save").disabled=false;}
}
function enablePicking(){
    $("pick").onclick=async()=>{
        $("view").value="full";$("norm").checked=false;
        await refresh();picking=true;$("picks").textContent="Click on filtered A";
    };
    $("product").onclick=event=>{
        if(!picking||!displayed)return;
        const [left,bottom,width,height,start,end]=displayed.box;
        const x=event.offsetX/$("product").clientWidth,y=1-event.offsetY/$("product").clientHeight;
        if(x<left||x>left+width||y<bottom||y>bottom+height)return;
        picks.push(start+(end-start)*(x-left)/width);
        picking=false;
        const mark=document.createElement("i");
        mark.className="pick";
        mark.style.cssText="left:"+($("product").offsetLeft+event.offsetX)+"px;top:10%;height:80%";
        $("mainFigure").append(mark);
        $("picks").textContent=picks.join(", ")+" µs";
    };
    $("undo").onclick=()=>{picks.pop();document.querySelector(".pick:last-child")?.remove();$("picks").textContent=picks.join(", ");};
    $("savePicks").onclick=async()=>{
        if(!picks.length)return;
        const result=await read("/picks",{channel:$("ch").value,times:JSON.stringify(picks)});
        saveFile("data:application/json;base64,"+result.data,"arrivals-"+val("a")+".json");
    };
}
function initialize(){
    const group=location.hash==="#dds"?"DDS":"calibrazione";
    const files=parent.inventory.files.filter(path=>path.startsWith(group+"/"));
    $("group").textContent=group;
    $("source").replaceChildren(...files.map(path=>new Option(path.slice(group.length+9),path)));
    $("source").onchange=acquire;$("ch").onchange=openChannel;
    $("snrCut").onchange=()=>refresh();
    $("a").onchange=()=>setTarget(0);$("b").onchange=()=>setTarget(1);
    for(const id of ["stress","bscan"]){
        $(id).onclick=event=>{
            if(!overview)return;
            const x=(event.offsetX-45)/($(id).clientWidth-57);
            $(target).value=Math.round(x*(overview.count-1));refresh();
        };
    }
    enablePicking();
    new ResizeObserver(()=>{if(document.body.offsetHeight)frameElement.style.height=(document.body.offsetHeight+24)+"px"}).observe(document.body);
    addEventListener("resize",()=>requestAnimationFrame(draw));
    addEventListener("unhandledrejection",event=>{
        $("caption").textContent=event.reason.message;
        $("summary").textContent=event.reason.message;
    });
    $("stress").parentElement.hidden=true;
    if(files.length)acquire();
    else $("summary").textContent="Nessuna acquisizione disponibile";
}
initialize();
