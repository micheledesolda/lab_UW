const $=id=>document.getElementById(id);
let mode=0,page='map',selected=0,record=80;
let products,active,inspected;
let fileLabel="";
const names=["Ispezione e selezione","Calibrazione","Inversione globale","Inversione locale"];
const docs=[
{script:"inspect_waveforms.py",desc:"Esplora i dati, sincronizza la meccanica e seleziona le acquisizioni.",input:["Registrazioni Mistras","Meccanica richiesta per la selezione DDS","Finestre e filtri"],output:["Esito dell'ispezione","Dataset selezionato","Diagnostiche e provenienza"],objects:["UltrasonicData","PlotStyle","InspectionConfig"],steps:["Apri le acquisizioni","Seleziona canali e record","Filtra le tracce complete","Estrai il diretto","Sincronizza la meccanica","Applica il criterio di selezione","Salva le tracce originali e i dati meccanici"],state:"Operativo · Selezione da integrare",eq:"Δdᵢ = dᵢ − dᵣ",text:"Il confronto adattivo considera la traccia candidata e l'ultima traccia selezionata. La soglia deve essere riferita alla variabilità del rumore."},
{script:"calibration.py",desc:"Identifica la perturbazione meccanica e la risposta dei trasduttori.",input:["Acquisizioni di calibrazione ispezionate","Blocco e montaggi","Eccitazione e circuiti"],output:["Risposte analitiche","Velocità particellare progressiva","Correzione numerica","Calibrazione HDF5"],objects:["Calibration","Source","Receiver","HomogeneousMedium","UltrasonicModeler","InstrumentInversion","SourceInversion"],steps:["Costruisci l'esperimento","Simula la risposta analitica","Identifica i parametri fisici","Valuta la soluzione","Trasferisci al solver FD","Correggi la sorgente","Valida e salva"],state:"Analitica S disponibile",eq:"F<sub>T</sub> = H<sub>T</sub>V<sub>Th</sub> − Z<sub>T</sub>v<sub>T</sub><br>F<sub>R</sub> = −Z<sub>R</sub>v<sub>R</sub><br>V<sub>out</sub> = H<sub>R</sub>v<sub>R</sub>",text:"Le forze ai montaggi dipendono dalla risposta meccanica del mezzo. L'identificazione della componente progressiva richiede una convenzione spaziale esplicita."},
{script:"global_inversion.py",desc:"Esplora i modelli fisici compatibili con una prima osservazione.",input:["Dataset DDS selezionato","Risposta strumentale compatibile"],output:["Spazio dei parametri","Modelli candidati","Superfici di misfit"],objects:["DDS","UltrasonicModeler","MaterialModel1D"],steps:["Prima acquisizione della selezione e banda","Configura il dominio","Esplora i parametri","Confronta i minimi","Salva la ricerca"],state:"Da ristrutturare",eq:"m̂ = arg min<sub>m ∈ Θ</sub> J(F(m), d)",text:"Ricerca del minimo nell'insieme dei parametri fisicamente ammissibili. Conservare i candidati per confrontare inizializzazioni differenti."},
{script:"local_inversion.py",desc:"Ricostruisci i profili materiali lungo l'esperimento.",input:["Dataset DDS","Risposta strumentale","Modello globale compatibile"],output:["Profili per acquisizione","Misfit e diagnostiche","Stato di ripartenza"],objects:["DDS","MaterialInversion","Grid1D","MaterialModel1D","UltrasonicModeler"],steps:["Ricostruisci il modello iniziale","Definisci la griglia locale","Rivaluta il misfit","Inverti i profili","Registra i predecessori","Salva lo stato"],state:"Da ristrutturare",eq:"ρu<sub>tt</sub> = ∂<sub>z</sub>(M u<sub>z</sub> + η u<sub>zt</sub>) + f",text:"Equazione incrementale di Kelvin–Voigt. M = ρc² e η = ρν. La forza f è riferita all'unità di volume."}
];
function loadProject(v){$("frames").replaceChildren();ref=null;
products=[[],[],[],[]];active=[null,null,null,null];inspected={dds:false,cal:false};
page="map";selected=0;render()
}
function can(i){
if(i===0)return true;
if(i===1)return inspected.cal&&inspected.dds;
if(i===2)return !!active[0]&&!!active[1]?.verified&&active[0].wave===active[1].wave;
return !!active[2]&&compatible(2,active[2])
}
function compatible(i,p){
if(!p)return false;
if(i<2)return true;
return p.dataset===active[0]?.id&&p.cal===active[1]?.id&&(i===2||p.global===active[2]?.id)
}
function add(i,name,extra={},draw=true){
let p={id:["D","C","G","L"][i]+String(products[i].length+1).padStart(3,"0"),name,wave:"S",verified:i===1,...extra};
if(i>=2){p.dataset=active[0].id;p.cal=active[1].id}
if(i===3)p.global=active[2].id;
products[i].push(p);active[i]=p;
if(draw){reconcile();page="map";render();toast("Prodotto dimostrativo creato · "+p.id)}
}
function reconcile(){
for(let i=2;i<4;i++)if(!compatible(i,active[i]))active[i]=products[i].find(p=>compatible(i,p))||null
}
function pick(i,id){
let p=products[i].find(q=>q.id===id);
if(!p)return;
active[i]=p;
if(i>=2){active[0]=products[0].find(x=>x.id===p.dataset);active[1]=products[1].find(x=>x.id===p.cal)}
if(i===3)active[2]=products[2].find(x=>x.id===p.global);
reconcile();render()
}
function toast(s){$('toast').textContent=s;$('toast').style.display="block";clearTimeout(window.toastTimer);window.toastTimer=setTimeout(()=>$('toast').style.display="none",3000)}
function setMode(m){mode=m;page="map";render()}
function map(){page="map";render()}
function show(i){selected=i;page="map";render();$('details').scrollIntoView({behavior:"smooth",block:"nearest"})}
function inspect(type){page="inspect";kind=type;render()}
function product(i){
let p=active[i];
return `<div class="product ${!p?'empty':''}">
<span class="label">${["Dataset selezionato","Risposta strumentale","Modello iniziale","Profili materiali"][i]}</span>
${products[i].length?`<select aria-label="Seleziona prodotto" onchange="pick(${i},this.value)"><option value="" ${!p?'selected':''} disabled>Seleziona prodotto</option>${products[i].map(q=>`<option value="${q.id}" ${q===p?'selected':''}>${q.id} · ${q.name}</option>`).join("")}</select><small>${products[i].length} prodotti${p?.cal?" · "+p.dataset+" + "+p.cal:""}</small>`:`<span class="muted">Nessun prodotto</span>`}</div>`
}
function stage(i){
let d=docs[i],ready=can(i),p=active[i];
if(i===0&&mode===0){
 const action=(k,label,hint)=>`<button class="inspectAction ${inspected[k]?'checked':''}" onclick="inspect('${k}')" aria-label="${label}. ${hint}">${label}${inspected[k]?' ✓':''}<span class="tip" role="tooltip">${hint}</span></button>`;
 return `<div class="stage">${product(0)}<div class="procedure ready first"><button class="stageTitle" onclick="show(0)">01 · ${names[0]}</button>${action('dds','Ispeziona DDS','Confronta le onde con i dati meccanici e salva la selezione.')}${action('cal','Ispeziona calibrazione','Esamina le onde sul blocco di riferimento e conferma la selezione.')}</div></div>`
}
let state=p?"Completata · Ripeti":ready?"Disponibile →":"○ Requisiti mancanti";
return `<div class="stage" data-stage="${i}">${mode===0?product(i):`<div class="product"><span class="label">${mode===1?"Sviluppo":"Fondamento"}</span><strong>${mode===1?d.state:["Elaborazione","Elettromeccanica","Problema inverso","Viscoelasticità"][i]}</strong></div>`}
<button class="procedure ${mode===0?(p?'done':ready?'ready':'lock'):''} ${selected===i?'selected':''}" onclick="show(${i})"><span class="label">0${i+1}</span><strong>${names[i]}</strong><small>${d.desc}</small><div class="state">${mode===0?(ready?state:requirements(i)):mode===1?"Esamina struttura →":"Consulta equazioni →"}</div></button></div>`
}
const list=a=>a.map((s,i)=>`<div class="entry"><b>${String(i+1).padStart(2,"0")}</b>${s}</div>`).join("");
function requirements(i){
if(i===1)return "Da ispezionare · "+[!inspected.dds&&"DDS",!inspected.cal&&"calibrazione"].filter(Boolean).join(" e ");
if(i===3&&!can(2))return requirements(2);if(i===2&&active[0]&&active[1])return !active[1].verified?"Risposta numerica da verificare.":"Canali DDS e calibrazione incompatibili.";if(i===2)return "Occorrono un dataset DDS e una risposta strumentale compatibile.";
if(i===3)return "Occorre una ricerca globale compatibile con i prodotti selezionati.";
return "";
}
function study(){add(1,ref.wave+" · solo analitica",{...ref,verified:false})}
function launch(i){
if(i===0){inspect("dds");return}
if(!can(i))return;
if(i===1){add(1,ref.wave+" · numerica verificata (demo)",{...ref,verified:true});return}add(i,["","S · 70 V · 100 ns","Ricerca globale","Serie di profili"][i]+" · "+active[0].wave,{wave:active[0].wave});
}
function details(){
let i=selected,d=docs[i],p=active[i];
let content="";
if(mode===0){
content=`<div class="col"><h3>Procedura</h3>${list(d.steps)}</div>
<div class="col"><h3>Ingressi</h3>${list(d.input)}<h3 style="margin-top:18px">Prodotti</h3>${list(d.output)}</div>
<div class="col"><h3>Operazioni</h3>
${i===0?`<p>${can(1)?"Entrambe le ispezioni completate.":requirements(1)}</p>`:`${can(i)?`${i===1?'<button class="btn" onclick="study()">Simula solo analitica</button>':""}<div class="summary">${p?"Prodotto attivo <strong>"+p.id+"</strong>":"Tutti i requisiti disponibili."}</div><button class="btn primary" onclick="launch(${i})">${p?"Simula nuova esecuzione":"Simula esecuzione"}</button>`:`<div class="muted">${requirements(i)}</div><button class="btn" style="margin-top:14px" onclick="${"show(0)"}">Esamina ingressi →</button>`}`}
${p?`<div style="margin-top:18px"><h3>Provenienza</h3>${list([p.name,p.dataset&&"Dataset "+p.dataset,p.cal&&"Calibrazione "+p.cal,p.global&&"Ricerca "+p.global,p.interval_s&&p.interval_s.join(" – ")+" s",p.count&&p.count+" onde"].filter(Boolean))}</div>`:""}
</div>`
}else if(mode===1){
content=`<div class="col"><h3>Interfaccia pubblica prevista</h3><span class="chip">${d.script}</span><p><button class="btn primary" onclick="procedureCode(${i})">Apri pseudocodice</button></p><details class="reading"><summary>Procedura completa</summary>${guide.docs["p"+i]}</details></div>
<div class="col"><h3>Oggetti coinvolti</h3>${d.objects.map(o=>`<button class="chip" onclick="method('${o}')">${o}</button>`).join("")}<div id="method" style="margin-top:14px"><p class="muted">Seleziona una classe per consultarne i metodi.</p></div></div>
<div class="col"><h3>Procedura</h3>${list(d.steps)}<h3>Ingressi</h3>${list(d.input)}<h3>Prodotti</h3>${list(d.output)}<div class="summary">${d.state}</div></div>`
}else{
content=`<div class="col"><h3>Modello</h3><div class="eq">${d.eq}</div><p>${d.text}</p></div>
<div class="col"><h3>Documentazione prevista</h3>${list(["Derivazione delle equazioni","Convenzioni e unità","Ipotesi fisiche","Limiti di validità","Riferimenti bibliografici","Verifiche indipendenti"])}</div>
<div class="col"><h3>Implementazione</h3>${d.objects.map(o=>`<button class="chip" onclick="method('${o}')">${o}</button>`).join("")}<div id="method"></div><p class="muted">Equazioni dimostrative. La documentazione completa sarà collegata a Sphinx.</p></div>`
}
return `<div class="panel" style="margin-top:18px" id="details"><div class="paneltop"><div><div class="label">${d.script}</div><h2 style="margin:5px 0 0">${names[i]}</h2></div><div class="row"><button class="btn" onclick="setMode(1)">Sviluppo</button><button class="btn" onclick="setMode(2)">Equazioni</button></div></div><div class="content">${content}</div></div>`
}
function render(){
$('modes').innerHTML=["Scientifica","Sviluppo","Teoria"].map((x,i)=>`<button class="${mode===i?'active':''}" onclick="setMode(${i})">${x}</button>`).join("");
for(const f of $("frames").children)f.hidden=true;if(page==="inspect"){renderInspection();return}
$('main').innerHTML=`<div class="heading"><div><h1>${["Progetto sperimentale","Architettura di riferimento","Documentazione scientifica"][mode]}</h1><p class="muted">${["Dalle acquisizioni ai profili materiali.","Seleziona una procedura e consulta le responsabilità delle classi.","Equazioni, assunzioni e implementazioni associate."][mode]}</p></div></div>
<div class="panel"><div class="paneltop"><span class="label">Procedure e prodotti</span><span class="muted">${mode===0?"Seleziona un prodotto per cambiare campagna":"Vista indipendente dai dati disponibili"}</span></div>
<div class="flow">${[0,1,2,3].map(stage).join("")}</div>
<div class="info row spread"><div class="legend"><span><i class="dot good"></i>Disponibile</span><span><i class="dot plan"></i>Prodotto</span><span><i class="dot" style="background:#bbc8d0"></i>Bloccata</span></div><span>${mode===0?"Le esecuzioni precedenti rimangono disponibili.":"Specifiche progettuali dimostrative."}</span></div></div>
<div class="extras"><button class="extra" onclick="extra('analysis')"><strong>Analisi scientifiche ↗</strong><span class="muted">Profili · Variabili di stato · Stress e slip · Predittività</span></button><button class="extra" onclick="extra('validation')"><strong>Validazione numerica ↗</strong><span class="muted">Risoluzione · Identificabilità · Sensibilità · Incertezze</span></button></div>${details()}${mode===1?development():mode===2?theory():""}`;
}
function extra(k){
let analysis=k==="analysis";
$('details').innerHTML=`<div class="pad"><h2>${analysis?"Analisi scientifiche":"Validazione numerica"}</h2><p class="muted">${analysis?"Suite aperta per la ricerca sulla meccanica della faglia.":"Studi numerici indipendenti per delimitare le interpretazioni ammissibili."}</p>${list(analysis?["Profili e medie regionali","PCA e variabili di stato","Ricostruzione dello stress","Ricostruzione dello slip","Ipotesi alternative e osservazioni complementari"]:["Risoluzione delle zone di taglio","Sensibilità a densità e dissipazione","Incertezza strumentale","Dipendenza dalle condizioni iniziali"])}<p class="notice">${analysis&&!active[3]?"Profili materiali ancora da produrre.":"Anteprima delle funzionalità."}</p></div>`;
$('details').scrollIntoView({behavior:"smooth"})
}
let kind="dds";
let ref=null;
const related=[[3,4],[5,6,7],[5,8],[5,9]];
docs.forEach((d,i)=>{d.objects=Object.keys(guide.objects).filter(k=>guide.objects[k][0].includes([4,6,8,9][i])||(i===1&&guide.objects[k][0].includes(7)));delete d.code});
function renderInspection(){
    if (!inventory.files) {
        page = "map";
        toast("Seleziona prima un progetto");
        $("choose").click();
        return;
    }
    $("main").innerHTML = '<div class="row"><button class="btn" onclick="map()">← Mappa del progetto</button><strong>Ispezione · ' +
        (kind === "dds" ? "DDS" : "Calibrazione") + '</strong> · ' + "Dati reali" + '</div>';
    let frame = $("view-" + kind);
    if (!frame) {
        frame = document.createElement("iframe");
        frame.id = "view-" + kind;
        frame.title = "Inspection · " + kind;

            $("frames").replaceChildren();
            frame.src = "/inspection.html#" + kind;

        $("frames").appendChild(frame);
    }
    frame.hidden = false;
    if (frame.contentWindow?.draw) frame.contentWindow.requestAnimationFrame(frame.contentWindow.draw);
    window.scrollTo(0,0);
}
const escapeCode=t=>t.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
function readPanel(title,body){
 $('topic').textContent=title;$('reading').innerHTML=body;
 const panel=$('reader');if(!panel.open)panel.showModal();panel.scrollTop=0
}
function exampleText(e,term){
 const code=escapeCode(e[1]);
 return '<h3>'+escapeCode(e[0])+'</h3><small>docs/procedures.md · '+e[2]+'</small><pre>'+(term?code.replaceAll(term,'<mark>'+term+'</mark>'):code)+'</pre>'
}
const spans=[[205,390],[390,695],[707,823],[823,1019]];
function procedureCode(i){
 const [lo,hi]=spans[i];
 readPanel(docs[i].script+' · Pseudocodice',examples.filter(e=>e[2]>=lo&&e[2]<hi).map(e=>exampleText(e)).join('')+'<details><summary>Procedura completa</summary>'+guide.docs['p'+i]+'</details>')
}
function browse(o,j=-1){
 const entry=sources[o],op=operations[o][j],term=op||o;
 const snippet=entry&&(op?entry[3][op]:entry[4]);
 const ids=guide.objects[o][0],contexts=spans.map(([lo,hi],i)=>docs[i].objects.includes(o)||related[i].some(n=>ids.includes(n)));
 const allowed=e=>e[2]>=91&&(e[2]<205||spans.some(([lo,hi],i)=>contexts[i]&&e[2]>=lo&&e[2]<hi));
 const direct=examples.filter(e=>allowed(e)&&new RegExp('\\b'+term+'\\b').test(e[1])&&(!op||!['open','from_file','from_medium'].includes(op)||e[1].includes(o+'.'+op)));
 const fallback=examples.filter(e=>allowed(e)&&e[1].includes(o));
 const buttons=['Classe',...operations[o]].map((n,k)=>'<button class="chip '+(k-1===j?'active':'')+'" onclick="browse(\''+o+'\','+(k-1)+')">'+n+'</button>').join('');
 const actual=snippet?'<details '+(direct.length?'':'open')+'><summary>Codice disponibile · '+entry[2]+'</summary><p>'+entry[0]+' · riga '+snippet[0]+' · '+entry[1]+'</p><pre>'+escapeCode(snippet[1])+'</pre></details>':'<p>Nessun sorgente verificato per questa voce.</p>';
 const usage=direct.length?direct.map(e=>exampleText(e,term)).join(''):'<p>Nessun esempio specifico approvato. Consulta il contesto della classe o la scheda di sviluppo.</p>'+fallback.slice(0,1).map(e=>exampleText(e,o)).join('');
 readPanel(o+(op?' · '+op:''),buttons+'<p class="muted">Sorgenti degli allegati · stato della repository locale da verificare.</p>'+actual+'<h2>Pseudocodice · uso previsto</h2>'+usage+ids.map(n=>'<details><summary>'+n+' · '+guide.cards[n-1].title+'</summary>'+guide.cards[n-1].html+'</details>').join(''))
}

function method(o){
 const [ids,methods]=guide.objects[o];
 $('method').innerHTML='<strong>'+o+'</strong><p>'+ids.map(linkCard).join(' ')+'</p>';browse(o);
 document.querySelectorAll('[data-stage]').forEach(el=>el.classList.toggle('match',docs[+el.dataset.stage].objects.includes(o)));
 guide.cards.forEach((c,i)=>$('card'+(i+1))?.classList.toggle('match',ids.includes(i+1)))
}
function linkCard(n){return '<button class="chip" onclick="openCard('+n+')">'+String(n).padStart(2,'0')+' · '+guide.cards[n-1].title+'</button>'}
function openCard(n){if(mode!==1)setMode(1);const c=$('card'+n);c.open=true;c.scrollIntoView({block:'start'})}
function readDoc(k,label){return '<details><summary>'+label+'</summary>'+guide.docs[k]+'</details>'}
function theoryBody(i){return '<h3>'+names[i]+'</h3><div class="eq">'+docs[i].eq+'</div><p>'+docs[i].text+'</p><p>'+[
'Δd nelle unità di acquisizione. Confrontare con il rumore sulla stessa finestra. Verificare che a soglia zero tutte le onde ammissibili siano selezionate.',
'F in N, v in m/s, Z in N·s/m, tensione in V. Reazione opposta alla velocità locale. Verificare fase e scala sul blocco e confrontare gli echi senza perdite intrinseche nell’acciaio.',
'Confrontare dati e sintetici sulla stessa scala e finestra. Verificare il recupero del modello assegnato su dati sintetici.',
'In SI, u in m, M in Pa, η in Pa·s e f in N/m³. Verificare separatamente il residuo e lo scarto dai profili assegnati.'
][i]+'</p>'}
function theory(){return '<section class="panel pad reading">'+theoryBody(selected)+readDoc('p'+selected,'Procedura e ipotesi')+readDoc('validation','Verifiche')+readDoc('questions','Problemi aperti')+'</section>'}
function development(){return '<section class="panel pad reading"><h2>Commit · '+names[selected]+'</h2>'+related[selected].map(linkCard).join('')+guide.cards.map((c,i)=>{
 let n=i+1,idx=related.findIndex(ids=>ids.includes(n));
 return '<details id="card'+n+'"><summary>'+c.raw.split('\n')[0].slice(4)+(c.status==='Completed'?' · Completata':'')+'</summary><div class="pair"><article>'+c.html+'</article><aside><h3>Implementazione · piano §7</h3>'+([['AGENTS.md · development_plan.md · docs/'],['docs/architecture.html · anteprima'],null,null,null,null,null,null,null,null,['Collegamento Python previsto nel commit 11.'],['Analisi rinviata alla revisione della tesi.']][i]||c.impl).map(x=>'<p>'+x.replace(/\b(Keep|Retain|Replace|Remove|Introduce)\b/g,'<strong>$1</strong>')+'</p>').join('')+'<h3>Dipendenze</h3>'+c.deps.map(linkCard).join('')+'<div>'+Object.entries(guide.objects).filter(([o,[ids]])=>ids.includes(n)).map(([o])=>'<button class="chip" onclick="method(\''+o+'\');document.getElementById(\'method\').scrollIntoView()">'+o+'</button>').join('')+'</div></aside></div>'+(idx>=0?theoryBody(idx)+readDoc('p'+idx,'Pseudocodice completo'):'')+readDoc(n===10?'validation':'examples','Esempi')+readDoc('owners','Responsabilità e moduli')+readDoc('questions','Problemi aperti')+'</details>'
 }).join('')+readDoc('config','Configurazione')+readDoc('rules','AGENTS.md')+readDoc('plan','Piano completo')+'</section>'}


window.inventory = {};
function displayProject(info) {
    window.inventory = info;
    window.inspectionSettings = new Map();
    if (info.files) {
        const dds = info.files.filter(path => path.startsWith("DDS/")).length;
        $("path").textContent = info.name + " · DDS " + dds + " · Calibrazioni " + (info.files.length-dds);
        $("status").textContent = dds && !info.mechanical ?
            "Solo ultrasuoni · manca DDS/mechanical_data/" + info.name + "_data_rp" : "Ispezione locale";
    }
    loadProject("new");
}

async function selectProject(choose) {
    $("choose").disabled = true;
    $("feedback").hidden = true;
    try {
        const response = await fetch(choose ? "/choose" : "/project", {method: choose ? "POST" : "GET"});
        if (!response.ok) throw new Error(await response.text());
        const info = await response.json();
        if (!choose || info.files) displayProject(info);
    } catch (error) {
        $("feedback").hidden = false;
        $("feedback").textContent = "Progetto invariato. " + error.message;
    } finally {
        $("choose").disabled = false;
    }
}
$("choose").onclick = () => selectProject(true);
selectProject(false);
