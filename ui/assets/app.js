import {t, language, locale, setLanguage, applyTranslations, translationFor, renderTranslation} from "./i18n.js?v=20261118-polish";
import {taskLabelColor} from "./colors.js?v=20261118-polish";
import {Timeline, currentPrediction, drawOverview, formatTime, thresholdEvents} from "./timeline.js?v=20261118-polish";
import {submitCompatibleModels} from "./inference.js?v=20261118-polish";
import {isMatched} from "./channels.js?v=20261118-polish";
import {openChannelDialog} from "./channel_dialog.js?v=20261118-polish";
import {activeModelEvents, correctionRange, saveCorrection, selectionAt, selectedCorrections} from "./corrections.js?v=20261118-polish";

import {knownSessions, sessionSnapshot, rememberKnownSession, sessionURL} from "./sessions.js?v=20261118-polish";

const $ = id => document.getElementById(id);
const localizedText = new Map();
const text = (id, value) => {
  const translation = translationFor(value);
  if (translation) localizedText.set(id, translation); else localizedText.delete(id);
  $(id).textContent = value;
};
const show = (id, visible = true) => { $(id).hidden = !visible; };
const sessionPath = id => `/api/v1/sessions/${encodeURIComponent(id)}`;
const taskNames = {sleep:"Schlafstadium",sleep_stage:"Schlafstadium",arousal:"Arousal",breathing:"Atmung",desaturation:"Desaturation"};
const classNames = {wake:"W",w:"W",n1:"N1",n2:"N2",n3:"N3",rem:"REM",arousal:"Arousal",no_arousal:"Kein Arousal",apnea:"Apnoe",hypopnea:"Hypopnoe","regular breathing":"Reguläre Atmung",desaturation:"Desaturation","no desaturation":"Keine Desaturation"};
const taskName = task => taskNames[task.task || task.id] ? t(taskNames[task.task || task.id]) : task.name || task.id || task.task;
const className = label => classNames[String(label).toLowerCase()] ? t(classNames[String(label).toLowerCase()]) : label;
const state = {
  connected:false, file:null, models:[], session:null, title:t("Aufzeichnung"), channels:[], channelDraft:[],
  range:[0,120], time:0, interval:null, taskId:null, tasks:[], predictions:new Map(), modelEvents:new Map(), loading:new Set(), thresholds:{},
  annotations:{edits:[],labels:[],events:[]}, expanded:new Set(), absolute:false,
  view:makeViewId(), revision:0, frameReady:false, plotLoaded:false, generation:0, rangeRequest:0,
  predictionAbort:null, predictionTimer:null, job:null, jobStream:null, jobTimer:null, jobEpoch:0,
  export:null, busy:false, mutation:false, inputIssues:new Map(), selection:null, mode:"pan", correction:null, displayRange:null, predictionRange:null, overview:new Map(),
};
let profiles = readStorage(localStorage,"sleepwalker.servers",[]);
if (!Array.isArray(profiles)) profiles = [];

function makeViewId() {
  // randomUUID requires HTTPS on LAN hosts; getRandomValues also works on HTTP.
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return [...crypto.getRandomValues(new Uint8Array(16))].map(value=>value.toString(16).padStart(2,"0")).join("");
}

function element(tag, content, cls) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (cls) node.className = cls;
  return node;
}
function readStorage(storage,key,fallback) { try { return JSON.parse(storage.getItem(key)) ?? fallback; } catch { return fallback; } }
function writeStorage(storage,key,value) { try { if (value === null) storage.removeItem(key); else storage.setItem(key,JSON.stringify(value)); } catch { /* Browsing without persistence is supported. */ } }
const recentKey="sleepwalker.sessions";
const recentStates=new Map();
let recentCheck=0;
function savedSessions() {return knownSessions(readStorage(localStorage,recentKey,[]));}
function rememberSession() {
  if (!state.session) return;
  const snapshot=sessionSnapshot(state);
  writeStorage(sessionStorage,"sleepwalker.session",snapshot);
  writeStorage(localStorage,recentKey,rememberKnownSession(savedSessions(),snapshot));
}
function setSessionURL(id) {history.replaceState(null,"",sessionURL(location.href,id));}
function forgetSession(id) {
  writeStorage(localStorage,recentKey,savedSessions().filter(item=>item.id!==id));recentStates.delete(id);
  if(readStorage(sessionStorage,"sleepwalker.session",null)?.id===id)writeStorage(sessionStorage,"sleepwalker.session",null);
}

// Confirmations fade on their own; errors stay until dismissed.
let noticeTimer;
function notice(message, error=false) {
  text("notice-text",message); $("notice").classList.toggle("error",error); show("notice");
  clearTimeout(noticeTimer);if(!error)noticeTimer=setTimeout(()=>show("notice",false),5000);
}
function errorMessage(error) {
  const messages = {
    SESSION_NOT_FOUND:t("Die Session ist abgelaufen oder wurde gelöscht. EDF oder Workspace erneut öffnen."),
    INVALID_STUDY:t("Die Datei ist keine lesbare EDF-Aufzeichnung."), FILE_TOO_LARGE:t("Die Datei überschreitet die Uploadgrenze des Servers."),
    MISSING_REQUIRED_CHANNEL:t`Modell „${state.models.find(model=>model.id===error.details?.model_id)?.name||error.details?.model_id||t("unbekannt")}“: keine passende Kanalzuordnung für ${error.details?.channels?.join(", ")||t("die benötigten Eingänge")}. Die Signale können fehlen oder anders heißen.`,
    COMPUTE_UNAVAILABLE:t("Die Inferenzumgebung ist auf diesem Server nicht verfügbar."),
    JOB_ALREADY_RUNNING:t("Für diese Session läuft bereits ein Job."),
    MODEL_INCOMPATIBLE:t("Das Modell ist mit dieser Aufnahme oder den vorhandenen Ergebnissen nicht kompatibel."),
    INVALID_BUNDLE:t("Der Workspace ist beschädigt oder ungültig."), UNSUPPORTED_FORMAT_VERSION:t("Diese Workspace-Version wird vom Server nicht unterstützt."),
    RESOURCE_EXHAUSTED:t("Der Server hat zu wenig Rechenspeicher für diese Inferenz."),
    EXPORT_NOT_READY:t("Der Export ist noch nicht fertig."), INVALID_SESSION_STATE:t("Die Session ist noch nicht bereit."),
    EDIT_NOT_FOUND:t("Diese Änderung kann nicht mehr rückgängig gemacht werden. Den Verlauf aktualisieren."),
  };
  return messages[error.code] || t(error.message || "") || t("Die Anfrage ist fehlgeschlagen.");
}
function handleError(error) {
  if (error.name === "AbortError") return;
  if (error.code === "SESSION_NOT_FOUND" && state.session) {
    const id=state.session.id;closeView(true);recentStates.set(id,{missing:true});renderResume();
  }
  notice(errorMessage(error),true);
}
function parseError(data,status) {
  const detail = data?.error || {};
  const error = new Error(typeof detail.message === "string" ? detail.message : t`Anfrage fehlgeschlagen (HTTP ${status}).`);
  error.code=detail.code; error.details=detail.details; return error;
}
async function api(path,{json,...options}={}) {
  if (json !== undefined) { options.body=JSON.stringify(json); options.headers={...options.headers,"Content-Type":"application/json"}; }
  // Browsers report a request cancelled mid-body with different error types; the signal is reliable.
  const cancelled = () => new DOMException("Request cancelled.","AbortError");
  let response;
  try { response=await fetch(path,{credentials:"same-origin",...options}); }
  catch (error) {
    if(error.name === "AbortError" || options.signal?.aborted) throw cancelled();
    console.error("Request failed:", path, error);
    throw new Error(t("Verbindung zum Server unterbrochen. Die Session bleibt auf dem Server; erneut verbinden oder die Seite neu laden."));
  }
  if (response.status === 204) return null;
  let failure=null;
  const data=await response.json().catch(error => { if(options.signal?.aborted) throw cancelled(); failure=error; return null; });
  if (!response.ok) throw parseError(data,response.status);
  if (data === null) {
    console.error("Invalid response:", path, response.status, response.headers.get("content-type"), failure);
    throw new Error(t`Der Server hat keine gültige Antwort geliefert (HTTP ${response.status}, ${path.split("?")[0]}): ${failure?.message || "null"}`);
  }
  return data;
}
function bind(id,handler) { $(id).addEventListener("click",() => Promise.resolve().then(handler).catch(handleError)); }
function timeLabel(seconds) {
  if (!state.absolute || !state.session?.recording_start) return formatTime(seconds,true);
  const match=state.session.recording_start.match(/T(\d+):(\d+):(\d+(?:\.\d+)?)/);
  if (!match) return formatTime(seconds,true);
  const total=Number(match[1])*3600+Number(match[2])*60+Number(match[3])+seconds;
  const day=Math.floor(total/86400);
  return formatTime(total%86400,true)+(day ? ` (+${day})` : "");
}

function renderProfiles() {
  const select=$("server-profile"); select.replaceChildren(new Option(t("Aktuelle Instanz"),"current"));
  const list=$("server-list"); list.replaceChildren();
  for (const profile of profiles.filter(p => p && typeof p.origin === "string").slice(0,10)) {
    const name = ["Lokal","Local"].includes(profile.name) ? t("Lokal") : profile.name || profile.origin;
    select.add(new Option(name,profile.origin));
    const button=element("button",undefined,"saved-server");
    button.append(element("span",name),element("small",profile.origin));
    button.addEventListener("click",() => { $("server-address").value=profile.origin; select.value=profile.origin; });
    list.append(button);
  }
}
async function connect() {
  const address=new URL($("server-address").value || location.origin,location.origin);
  if (!["http:","https:"].includes(address.protocol) || address.username || address.password) throw new Error(t("Eine HTTP- oder HTTPS-Serveradresse ohne Zugangsdaten eingeben."));
  if (address.origin !== location.origin) {
    profiles=profiles.filter(p => p.origin !== address.origin);
    profiles.unshift({origin:address.origin,name:address.hostname === "localhost" || address.hostname === "127.0.0.1" ? t("Lokal") : address.host});
    writeStorage(localStorage,"sleepwalker.servers",profiles.slice(0,10));
    location.assign(`${address.origin}/ui/`);
    return;
  }
  $("connect").disabled=true;
  try {
    const [config,health,models]=await Promise.all([api("/ui/config"),api("/health"),api("/api/v1/models")]);
    if(config.ui !== "sleepwalker" || health.status !== "ok" || !Array.isArray(models.models)) throw new Error(t("Die Adresse stellt keine passende Sleepwalker-GUI bereit."));
    state.models=models.models; state.connected=true;
    text("connection-status",t("Verbunden")); $("connection-status").classList.add("connected");
    text("server-indicator",location.host); $("server-indicator").classList.add("connected");
    text("model-count",t`${state.models.length} Modelle verfügbar`);
    profiles=profiles.filter(p => p.origin !== location.origin);
    profiles.unshift({origin:location.origin,name:location.hostname === "localhost" || location.hostname === "127.0.0.1" ? t("Lokal") : location.host});
    writeStorage(localStorage,"sleepwalker.servers",profiles.slice(0,10)); renderProfiles(); renderModels(); renderResume();
  } catch (error) {
    state.connected=false; text("connection-status",t("Nicht verbunden")); $("connection-status").classList.remove("connected"); throw error;
  } finally { $("connect").disabled=false; updateOpenButtons(); }
}
function renderModels() {
  const tbody=$("models"); tbody.replaceChildren();
  const seen=new Set();
  for(const model of state.models) {
    const row=element("tr"),cell=element("td"),label=element("label"),input=element("input"),description=element("span",taskName(model));
    input.type="checkbox"; input.value=model.id; input.dataset.task=model.task; input.checked=!seen.has(model.task); seen.add(model.task);
    description.append(element("small",model.name),element("small",t`Benötigte Eingänge: ${model.input_channels.join(", ")}`)); label.append(input,description); cell.append(label);
    row.append(cell,element("td",`${model.output_resolution} s`,"mono"),element("td",model.classes.map(className).join(", "),"model-classes"));
    input.addEventListener("change",() => { if(input.checked) for(const other of tbody.querySelectorAll("input")) if(other !== input && other.dataset.task === input.dataset.task) other.checked=false; updateOpenButtons(); });
    tbody.append(row);
  }
  if(!state.models.length) { const row=element("tr"),cell=element("td",t("Keine Modelle auf diesem Server eingerichtet. Signalansicht und Workspace-Import sind verfügbar."),"muted");cell.colSpan=3;row.append(cell);tbody.append(row); }
}
function updateOpenButtons() {
  $("open-signals").disabled=!state.connected || !state.file || state.busy;
  $("open-infer").disabled=!state.connected || !state.file || state.busy || !$("models").querySelector("input:checked");
  $("workspace-file").disabled=!state.connected || state.busy;
  $("edf-file").disabled=state.busy;
}
function setFile(file) {
  if (!file) return;
  if (!/\.edf$/i.test(file.name)) { notice(t("Bitte eine EDF-Datei auswählen."),true); return; }
  state.file=file; text("file-name",file.name); text("file-size",`${(file.size/1e6).toLocaleString(locale(),{maximumFractionDigits:1})} MB`); updateOpenButtons();
}
function upload(path,file,field) {
  return new Promise((resolve,reject) => {
    const xhr=new XMLHttpRequest(); xhr.open("POST",path);
    show("upload-progress"); $("upload-meter").value=0; text("upload-status",t("Upload wird gestartet …"));
    xhr.upload.onprogress=event => { if(event.lengthComputable) { const percent=event.loaded/event.total*100;$("upload-meter").value=percent;text("upload-status",percent>=100 ? t("Datei übertragen · wird geprüft …") : `Upload ${Math.round(percent)} %`); } };
    xhr.onload=() => { let data;try{data=JSON.parse(xhr.responseText);}catch{reject(new Error(t("Ungültige Antwort beim Upload.")));return;} if(xhr.status>=200&&xhr.status<300)resolve(data);else reject(parseError(data,xhr.status)); };
    xhr.onerror=() => reject(new Error(t("Upload unterbrochen. Verbindung prüfen. Eine eventuell bereits angelegte Session wird nach Ablauf automatisch bereinigt.")));
    const form=new FormData();form.append(field,file);xhr.send(form);
  });
}
async function openEDF(infer) {
  if (state.busy || !state.file) return;
  const file=state.file;state.busy=true; updateOpenButtons();
  try {
    const models=[...$("models").querySelectorAll("input:checked")].map(input=>input.value);
    const session=await upload("/api/v1/sessions",file,"files");
    await activateSession(session,{title:file.name});
    if(infer && models.length) await startInference(models);
  } finally {state.busy=false;show("upload-progress",false);updateOpenButtons();}
}
function renderResume() {
  const entries=savedSessions(),list=$("recent-sessions");list.replaceChildren();
  show("recent-sessions-panel",!state.session);
  $("refresh-sessions").disabled=!state.connected||state.busy;
  if(!entries.length){list.append(element("p",t("Noch keine Sessions in diesem Browser geöffnet."),"muted small"));return;}
  for(const saved of entries) {
    const row=element("div",undefined,"recent-session");row.dataset.sessionId=saved.id;
    const info=element("div"),status=recentStates.get(saved.id);
    info.append(element("strong",saved.title||t("Aufzeichnung")));
    const detail=status?.missing?t("Nicht mehr verfügbar · abgelaufen oder gelöscht"):status?.session?`${status.session.state==="ready"?t("Verfügbar"):t("Wird verarbeitet")} · ${formatTime(status.session.duration||0)}`:status?.error?t("Verbindung prüfen · Status unbekannt"):t("Wird geprüft …");
    info.append(element("span",detail,"muted small"),element("span",saved.id,"muted small mono"));
    const actions=element("div",undefined,"recent-session-actions"),join=element("button",t("Fortsetzen"));
    join.disabled=!state.connected||state.busy||Boolean(status?.missing);join.dataset.action="join";
    join.addEventListener("click",()=>resumeSession(saved.id).catch(handleError));
    const remove=element("button",t("Aus Liste entfernen"),"text-button small");remove.dataset.action="forget";
    remove.disabled=state.busy;remove.addEventListener("click",()=>{forgetSession(saved.id);renderResume();});
    actions.append(join,remove);row.append(info,actions);list.append(row);
  }
}
async function refreshRecentSessions() {
  if(!state.connected)return;
  const check=++recentCheck;
  renderResume();
  await Promise.all(savedSessions().map(async saved=>{
    try {const session=await api(sessionPath(saved.id));if(check===recentCheck)recentStates.set(saved.id,{session});}
    catch(error){if(check===recentCheck)recentStates.set(saved.id,error.code==="SESSION_NOT_FOUND"?{missing:true}:{error:true});}
  }));
  if(check===recentCheck)renderResume();
}
async function resumeSession(id) {
  if(state.busy||!id)return;
  state.busy=true;updateOpenButtons();renderResume();
  const tab=readStorage(sessionStorage,"sleepwalker.session",null);
  const saved=(tab?.id===id?tab:savedSessions().find(item=>item.id===id))||{id};
  try {
    const session=await api(sessionPath(id));recentStates.set(id,{session});
    await activateSession(session,{saved,title:saved.title});
    if(saved.job)watchJob(saved.job);
    else if(saved.export?.ready){state.export=saved.export;$("export-download").href=`/api/v1/exports/${encodeURIComponent(saved.export.id)}/download`;}
  } catch(error) {
    if(error.code==="SESSION_NOT_FOUND"){
      recentStates.set(id,{missing:true});
      if(readStorage(sessionStorage,"sleepwalker.session",null)?.id===id)writeStorage(sessionStorage,"sleepwalker.session",null);
      if(new URL(location.href).searchParams.get("session")===id){setSessionURL(null);writeStorage(sessionStorage,"sleepwalker.session",null);}
    }
    throw error;
  } finally {state.busy=false;updateOpenButtons();renderResume();}
}
async function startUI() {
  const previous=readStorage(sessionStorage,"sleepwalker.session",null);
  if(previous?.id)writeStorage(localStorage,recentKey,rememberKnownSession(savedSessions(),previous));
  await connect();
  const requested=new URL(location.href).searchParams.get("session")||previous?.id;
  if(requested&&!state.session&&!state.busy) {
    try {await resumeSession(requested);}catch(error){handleError(error);}
  }
  if(!state.session)await refreshRecentSessions();
}

function chooseChannels(signals) {
  const priorities=[/EEG|C3|C4|F3|F4/i,/EOG/i,/Airflow|Flow|Nasal/i,/Thorax|Chest/i,/SpO2|SaO2|SPO2/i];
  const chosen=[];
  for(const rule of priorities){const found=signals.find(s=>rule.test(s.label)&&!chosen.includes(s.id));if(found)chosen.push(found.id);}
  if(!chosen.length) chosen.push(...signals.slice(0,3).map(s=>s.id));
  return chosen;
}
function setViewer(visible) {
  show("entry",!visible);show("viewer",visible);
  for(const id of ["export-open","close-open","inspector-toggle"])show(id,visible);
}
function sendPlot(type,extra={}) { const frame=$("signal-frame"); if(frame.contentWindow) frame.contentWindow.postMessage({source:"sleepwalker-ui",type,...extra},location.origin); }
function requestPlot(action="view") {
  if(!state.frameReady || !state.session || state.session.state!=="ready")return;
  if(!state.channels.length)return;
  sendPlot("theme",{theme:document.documentElement.dataset.theme || "light"});
  sendPlot("view",{request:{session:state.session.id,view:state.view,channels:state.channels,range:state.range,duration:state.session.duration,initialize:!state.plotLoaded,revision:action==="heartbeat"?state.revision:++state.revision,action}});
  sendPlot("cursor",{time:state.time});
  sendPlot("mode",{mode:state.mode});
  sendPlot("interval",{range:state.interval});
}
function loadFrame() {
  const frame=$("signal-frame");
  if(!frame.getAttribute("src")){state.frameReady=false;frame.src="/ui/plot/";}
  else requestPlot();
}
async function activateSession(session,{title,saved}={}) {
  // The session holds only its state; the recording's signals come from their own endpoint.
  session={...session,signals:(await api(`${sessionPath(session.id)}/signals`)).signals};
  if(state.session && state.session.id!==session.id) sendPlot("close");
  state.generation++; state.predictionAbort?.abort();
  state.selection=null;state.correction=null;closeSelectionMenu();if($("correction-dialog").open)$("correction-dialog").close();
  state.view=makeViewId();
  state.plotLoaded=false;
  state.displayRange=null;state.predictionRange=null;state.session=session; state.title=title || saved?.title || t("Aufzeichnung"); state.predictions=new Map();state.modelEvents=new Map();state.overview=new Map();state.thresholds={...saved?.thresholds};state.annotations={edits:[],labels:[],events:[]};state.expanded=new Set((Array.isArray(saved?.expanded)?saved.expanded:[]).filter(id=>typeof id==="string"));state.inputIssues=new Map();renderInputIssues();
  const available=(session.signals||[]).map(s=>s.id);
  state.channels=Array.isArray(saved?.channels)?saved.channels.filter(c=>available.includes(c)):chooseChannels(session.signals||[]);
  if(!state.channels.length&&available.length)state.channels=chooseChannels(session.signals);
  state.range=[0,Math.min(120,session.duration||120)];state.time=0;state.interval=null;state.taskId=saved?.taskId||null;
  if(saved?.range&&Number.isFinite(saved.range[0])&&Number.isFinite(saved.range[1])&&session.duration)state.range=clampRange(saved.range[0],saved.range[1]);
  if(Number.isFinite(saved?.time))state.time=Math.max(0,Math.min(saved.time,(session.duration||1)-1e-6));
  state.absolute=Boolean(saved?.absolute);text("time-mode",state.absolute?t("Aufnahmeuhrzeit"):t("Zeit seit Aufnahmebeginn"));
  setInteractionMode(["select","zoom"].includes(saved?.mode)?saved.mode:"pan");setSessionURL(session.id);
  state.tasks=session.tasks||[];setViewer(true);text("study-title",state.title);text("study-meta",studyMeta(session));
  text("recording-start",session.recording_start?.replace("T"," ")||"—");text("expires-at",session.expires_at ? new Date(session.expires_at).toLocaleTimeString(locale()) : "—");
  show("plot-loading");show("signal-frame",session.state==="ready");
  state.job=saved?.job||null;state.export=saved?.export||null;
  updateTaskOptions();renderRange();renderContext();rememberSession();
  if(session.state==="ready") {loadFrame();await Promise.all([refreshTasks(),refreshAnnotations()]);}
  else text("plot-loading",t("Workspace wird wiederhergestellt …"));
  renderResume();
}
async function refreshTasks() {
  if(!state.session)return;const id=state.session.id,generation=state.generation;
  const result=await api(sessionPath(id));
  if(generation!==state.generation)return;
  state.tasks=result.tasks;updateTaskOptions();schedulePredictions();refreshOverview().catch(handleError);
}
// The whole night for the overview and for jumps: every epoch, and for event tasks just their events.
async function refreshOverview() {
  const id=state.session.id,generation=state.generation;
  await Promise.all(state.tasks.map(async task=>{
    const data=await api(`${sessionPath(id)}/predictions/${encodeURIComponent(task.id)}?max_points=${task.kind==="epoch"?100000:2000}`);
    if(generation===state.generation){state.overview.set(task.id,data);state.overviewRevision=(state.overviewRevision||0)+1;drawTimeline();}
  }));
}
function updateTaskOptions() {
  state.tasks.sort((a,b)=>{const order=["sleep","sleep_stage","arousal","breathing","desaturation"];const ai=order.indexOf(a.id),bi=order.indexOf(b.id);return (ai<0?99:ai)-(bi<0?99:bi)||a.name.localeCompare(b.name);});
  if(!state.tasks.some(t=>t.id===state.taskId))state.taskId=state.tasks[0]?.id||null;
  text("task-count",t`${state.tasks.length} Tasks`);renderContext();drawTimeline();
  if(!state.job)text("inference-state",state.tasks.length?t`${state.tasks.length} Ergebnisspuren`:t("Signale bereit"));
}
async function refreshAnnotations() {
  if(!state.session||state.session.state!=="ready")return;
  const generation=state.generation;const data=await api(`${sessionPath(state.session.id)}/annotations`);
  if(generation!==state.generation)return;
  state.annotations=data;
  if(["label","event"].includes(state.selection?.kind)) {
    const selected=state.selection,task=state.tasks.find(t=>t.id===selected.task);
    const current=task?selectionAt(task,state.predictions.get(task.id)||[],data,(selected.start+selected.end)/2,null,displayedEvents(task.id)):null;
    state.selection=current||{kind:"interval",task:selected.task,start:selected.start,end:selected.end};
    state.interval=[state.selection.start,state.selection.end];sendPlot("interval",{range:state.interval});
  }
  renderContext();renderHistory();drawTimeline();
}
function clampRange(start,end) {
  const duration=state.session?.duration||120,width=Math.max(.05,Math.min(duration,end-start));
  const left=Math.max(0,Math.min(duration-width,start));return[left,left+width];
}
function setRange(start,end,fromPlot=false) {
  if(!state.session||!Number.isFinite(start)||!Number.isFinite(end)||end<=start)return;
  const previewed=state.displayRange;state.displayRange=null;
  const next=clampRange(start,end);if(next.every((x,i)=>Math.abs(x-state.range[i])<1e-6)){if(previewed){renderRange();drawTimeline();}return;}
  if(state.selection||state.interval)selectTime(state.time);
  state.range=next;renderRange();schedulePredictions();drawTimeline();rememberSession();
  if(!fromPlot)requestPlot();
}
// Moves timeline and signals during a drag or wheel gesture, without requests; setRange settles it.
function previewRange(start,end,fromPlot=false) {
  if(!state.session||!Number.isFinite(start)||!Number.isFinite(end)||end<=start)return state.range;
  if(state.selection||state.interval)selectTime(state.time);
  state.displayRange=clampRange(start,end);
  text("range-label",`${timeLabel(state.displayRange[0])} – ${timeLabel(state.displayRange[1])}`);
  drawTimeline();
  if(!fromPlot)sendPlot("preview",{range:state.displayRange});
  return state.displayRange;
}
function renderRange() {
  text("range-label",`${timeLabel(state.range[0])} – ${timeLabel(state.range[1])}`);
  $("goto-time").value=formatTime(state.time);
  const width=state.range[1]-state.range[0];const choice=[30,120,300,900].find(n=>Math.abs(n-width)<1e-4);
  $("window-size").value=choice?String(choice):Math.abs(width-(state.session?.duration||0))<1e-4?"all":"";
  $("previous").disabled=state.range[0]<=1e-6;$("next").disabled=state.range[1]>=(state.session?.duration||0)-1e-6;
}
// Windows start on the epoch grid, so no epoch is cut at the edges.
function snap(time) {const step=state.tasks.find(t=>t.kind==="epoch")?.resolution;return step?Math.round(time/step)*step:time;}
function showFrom(start,width=state.range[1]-state.range[0]) {start=snap(start);setRange(start,start+width);}
function navigate(direction) {showFrom(state.range[0]+direction*(state.range[1]-state.range[0]));}
function zoom(factor) {const width=(state.range[1]-state.range[0])*factor;showFrom(state.time-width/2,width);}
// Brings a section into view with some context before it in reading direction.
function reveal(region,direction=1) {
  const width=state.range[1]-state.range[0];
  if(region.start<state.range[0]||region.end>state.range[1])showFrom(direction<0?region.end-width*2/3:region.start-width/3);
}
const uncertain=p=>Math.max(...Object.values(p.probabilities))<.6;
// What needs a look in the selected track: an uncertain epoch or an event; with changes, an own change.
function jump(direction,changes=false) {
  const task=state.tasks.find(t=>t.id===state.taskId),data=state.overview.get(task?.id);if(!data)return;
  const {labels,events}=state.annotations,own=[...labels.filter(l=>l.task===task.id).map(l=>({start:l.start,end:l.start+task.resolution})),...events.filter(e=>e.task===task.id)];
  const items=changes?own:task.kind==="epoch"?data.predictions.filter(p=>uncertain(p)&&!own.some(l=>Math.abs(l.start-p.start)<1e-6))
    :[...activeModelEvents(displayedEvents(task.id,data),state.annotations),...own];
  items.sort((a,b)=>a.start-b.start);
  const s=state.selection,from=s?(direction>0?s.end-1e-6:s.start+1e-6):state.time;
  const item=direction>0?items.find(i=>i.start>from):items.findLast(i=>i.end<from);
  const region=item&&selectionAt(task,data.predictions,state.annotations,(item.start+item.end)/2,null,displayedEvents(task.id,data));
  if(!region)return notice(t("Keine weitere Stelle in dieser Spur."));
  reveal(region,direction);selectRegion(region);
}
// With a selection, the arrow keys move to the neighbouring section, an interval by its own width; the window follows when it leaves the view.
function step(direction) {
  const selected=state.selection,task=state.tasks.find(t=>t.id===selected?.task);
  if(!selected)return navigate(direction);
  const width=selected.end-selected.start,time=direction<0?selected.start-1e-6:selected.end;
  const next=selected.kind==="interval"?{...selected,start:selected.start+direction*width,end:selected.end+direction*width}
    :task&&time>=0&&selectionAt(task,state.predictions.get(task.id)||[],state.annotations,time,null,displayedEvents(task.id));
  if(!next||next.start<-1e-6||next.end>state.session.duration+1e-6)return;
  reveal(next,direction);selectRegion(next);
}
function schedulePredictions() {
  // Loading starts now, not after the delay, so no "no prediction" flashes up meanwhile.
  state.loading=new Set(state.tasks.map(task=>task.id));
  clearTimeout(state.predictionTimer);state.predictionAbort?.abort();state.predictionTimer=setTimeout(()=>refreshPredictions().catch(handleError),130);
}
async function refreshPredictions() {
  if(!state.session||state.session.state!=="ready")return;
  const generation=state.generation,request=++state.rangeRequest,controller=new AbortController();state.predictionAbort=controller;
  const current=()=>generation===state.generation&&request===state.rangeRequest&&!controller.signal.aborted;
  // One window width on each side, like the signals, so panning shows predictions right away.
  const [start,end]=state.range,width=end-start,id=state.session.id;show("prediction-loading",state.tasks.length>0);
  const buffered=[Math.max(0,start-width),Math.min(state.session.duration,end+width)];
  try {
    // Each track appears as soon as its own response arrives, not with the slowest one.
    await Promise.all(state.tasks.map(async task=>{
      const response=await api(`${sessionPath(id)}/predictions/${encodeURIComponent(task.id)}?${new URLSearchParams({start:buffered[0],end:buffered[1]})}`,{signal:controller.signal});
      if(!current())return;
      state.predictions.set(task.id,response.predictions);state.modelEvents.set(task.id,response.events||[]);state.loading.delete(task.id);
      // An event picked from the coarser overview snaps to its exact bounds.
      const s=state.selection,hit=s?.task===task.id&&s.source==="model"&&selectionAt(task,response.predictions,state.annotations,(s.start+s.end)/2,null,displayedEvents(task.id));
      if(hit?.source==="model")selectRegion(hit);
      renderContext();drawTimeline();
    }));
    if(current())state.predictionRange=buffered;
  } finally {if(request===state.rangeRequest&&!controller.signal.aborted)show("prediction-loading",false);}
}
let legendKey="";
function renderTimelineLegend() {
  const key=language()+JSON.stringify(state.tasks.map(task=>[task.id,task.classes]));
  if(key===legendKey)return;legendKey=key;
  const legend=$("timeline-legend");legend.replaceChildren();
  for(const task of state.tasks){
    const group=element("div",undefined,"legend-task");group.append(element("span",taskName(task),"legend-task-name"));
    for(const label of task.classes){
      const item=element("span",undefined,"legend-class"),swatch=element("span",undefined,label===task.background_class?"legend-line":"legend-swatch");
      swatch.style.setProperty("--class-color",taskLabelColor(task,label));swatch.setAttribute("aria-hidden","true");
      item.append(swatch,element("span",className(label)));group.append(item);
    }
    legend.append(group);
  }
  legend.hidden=!state.tasks.length;
}
function drawTimeline() {
  renderTimelineLegend();
  drawOverview($("overview"),{tasks:state.tasks,overview:state.overview,events:id=>displayedEvents(id,state.overview.get(id)),annotations:state.annotations,duration:state.session?.duration,range:state.displayRange||state.range,left:timeline.left,right:timeline.right,title:t("Ganze Aufnahme"),
    key:[state.overviewRevision,state.tasks.length,state.annotations.edits.length,JSON.stringify(state.thresholds),document.documentElement.dataset.theme,language()].join("|")});
  timeline.update({tasks:state.tasks,predictions:state.predictions,modelEvents:new Map(state.tasks.map(task=>[task.id,displayedEvents(task.id)])),loading:state.loading,annotations:state.annotations,expanded:state.expanded,range:state.displayRange||state.range,mode:state.mode,time:state.time,taskId:state.taskId,selection:state.selection,timeLabel,taskName,className,t});
}
const timeline=new Timeline($("timeline"),{
  select:(task,time,target)=>target?selectRegion(target,time):selectTime(time,task),
  interval:(task,start,end)=>selectRegion({kind:"interval",task,start,end}),
  context:openSelectionMenu,
  toggle:task=>{if(state.expanded.has(task))state.expanded.delete(task);else state.expanded.add(task);drawTimeline();rememberSession();},
  preview:range=>previewRange(range[0],range[1]),
  commit:range=>setRange(range[0],range[1]),
});
function selectTime(time,taskId=state.taskId,keepInterval=false) {
  if(!state.session)return;state.time=Math.max(0,Math.min(time,state.session.duration-1e-6));state.taskId=taskId;
  if(!keepInterval){state.interval=null;state.selection=null;}
  closeSelectionMenu();
  $("goto-time").value=formatTime(state.time);
  sendPlot("cursor",{time:state.time});sendPlot("interval",{range:state.interval});renderContext();drawTimeline();rememberSession();
}
// What a task says at a time, as in its track: a human change first, then the model.
function taskSummary(task,time) {
  const items=state.predictions.get(task.id)||[],prediction=currentPrediction(task,items,time);
  const hit=selectionAt(task,items,state.annotations,time,null,displayedEvents(task.id));
  const manual=hit?.kind==="label"||hit?.kind==="event"&&hit.source!=="model";
  // Outside an event, an event track shows nothing: the background class.
  const label=task.kind==="event"&&hit?.kind==="prediction"?task.background_class:hit?.label??prediction?.label;
  return {label,manual,value:prediction?.probabilities?.[label]};
}
function renderTaskRows() {
  const rows=$("task-rows"),focused=rows.contains(document.activeElement)?document.activeElement.dataset.task:null;
  rows.replaceChildren();
  for(const task of state.tasks) {
    const {label,manual,value}=taskSummary(task,state.time),row=element("button",undefined,"task-row");
    row.dataset.task=task.id;row.setAttribute("aria-pressed",String(task.id===state.taskId));
    const swatch=element("span",undefined,label&&label!==task.background_class?"legend-swatch":"legend-line");
    swatch.style.setProperty("--class-color",label?taskLabelColor(task,label):"transparent");
    row.append(swatch,element("span",taskName(task)),element("span",label?className(label):"—"),element("span",manual?"M":Number.isFinite(value)?`${Math.round(value*100)} %`:"","mono small"));
    rows.append(row);
    if(task.id===focused)row.focus();
  }
}
function renderContext() {
  renderTaskRows();
  const task=state.tasks.find(t=>t.id===state.taskId),items=state.predictions.get(state.taskId)||[];
  const prediction=currentPrediction(task,items,state.time);
  const selected=state.interval||(prediction&&task?.kind==="epoch"?[prediction.start,prediction.end]:null);
  text("selection-range",selected?`${timeLabel(selected[0])} – ${timeLabel(selected[1])}`:timeLabel(state.time));
  const selectionKind=state.selection?.source==="model"?t("Modell-Ereignis"):{interval:t("Markiertes Intervall"),event:t("Eigenes Ereignis"),label:t("Eigene Klassenkorrektur")}[state.selection?.kind];
  text("selection-meta",t`${selectionKind?selectionKind+" · ":task?.kind==="epoch"?t`${task.resolution}-s-Epoche · `:""}Zeitpunkt ${timeLabel(state.time)}`);
  text("prediction-label",prediction?className(prediction.label):"—");
  const confidence=prediction?.probabilities?.[prediction.label];text("prediction-confidence",Number.isFinite(confidence)?`${Math.round(confidence*100)} %`:"");
  const human=prediction&&task?.kind==="epoch"?state.annotations.labels.find(e=>e.task===task.id&&Math.abs(e.start-prediction.start)<1e-6):null;
  text("effective-label",human?t`Manuell: ${className(human.label)} · Modell: ${className(prediction.label)}`:prediction?t("Modellwahrscheinlichkeit"):t("Keine Vorhersage an diesem Zeitpunkt."));
  const probabilities=$("probabilities");probabilities.replaceChildren();
  for(const [label,value] of Object.entries(prediction?.probabilities||{})) {
    const row=element("div",undefined,"probability-row"),bar=element("div",undefined,"bar"),fill=element("span");fill.style.width=`${Math.max(0,Math.min(100,value*100))}%`;bar.append(fill);
    row.append(element("span",className(label)),bar,element("span",`${Math.round(value*100)} %`,"value mono"));probabilities.append(row);
  }
  show("probability-details",Boolean(prediction));
  const threshold=state.thresholds[task?.id];show("threshold-row",task?.kind==="event");
  $("threshold").value=threshold??.5;$("threshold-reset").disabled=threshold===undefined;
  text("threshold-value",threshold===undefined?t("höchste Klasse"):`${Math.round(threshold*100)} %`);
  $("selection-edit").disabled=state.mutation||!state.selection||!state.tasks.length;
  text("viewer-status",t`Auswahl: ${timeLabel(state.time)}${task?` · ${taskName(task)}`:""}${human?t(" · manuell korrigiert"):""}`);
  text("timeline-summary",task?t`${taskName(task)} bei ${timeLabel(state.time)}: ${human?className(human.label):prediction?className(prediction.label):t("keine Vorhersage")}`:t("Keine Ergebnisspuren verfügbar."));
}
// Patient fields only as the EDF states them; the sex code is shown as written, not interpreted.
function studyMeta(session) {
  let meta=t`${session.format?.toUpperCase()||"EDF"} · ${formatTime(session.duration||0)} · temporäre Session`;
  const {age,sex}=session.patient||{};
  if(Number.isFinite(age))meta=t`${meta} · ${t`${age} J.`}`;
  if(sex)meta=t`${meta} · ${t`Geschlecht: ${sex}`}`;
  return meta;
}
// Active reverts by target, decided from the end like on the server: reverting a revert restores its target.
function activeReverts(edits) {
  const undoneBy=new Map();
  for(const edit of [...edits].reverse())if(edit.operation==="revert"&&!undoneBy.has(edit.edit_id))undoneBy.set(edit.reverted_edit_id,edit);
  return undoneBy;
}
// Undo reverts the latest active change; redo reverts the latest revert of a change.
async function undo(redo=false) {
  const edits=state.annotations.edits,undoneBy=activeReverts(edits),byId=new Map(edits.map(e=>[e.edit_id,e]));
  const edit=redo?edits.findLast(e=>undoneBy.get(e.reverted_edit_id)===e&&byId.get(e.reverted_edit_id).operation!=="revert")
    :edits.findLast(e=>e.operation!=="revert"&&!undoneBy.has(e.edit_id));
  if(!edit)return;
  await mutateAnnotations(post=>post({operation:"revert",edit_id:edit.edit_id}));
  notice(redo?t("Änderung wiederhergestellt."):t("Änderung rückgängig gemacht."));
}
function renderHistory() {
  const container=$("history");container.replaceChildren();const edits=state.annotations.edits;
  if(!edits.length){container.append(element("p",t("Noch keine Änderungen."),"muted small"));return;}
  const byId=new Map(edits.map(e=>[e.edit_id,e])),undoneBy=activeReverts(edits);
  const shown=container.dataset.expanded==="true"?edits:[...edits].slice(-8);
  for(const edit of [...shown].reverse()) {
    const row=element("div",undefined,"history-item"),heading=element("div");
    heading.append(element("span",Number.isFinite(edit.start)?formatTime(edit.start,true):new Date(edit.created_at).toLocaleTimeString(locale()),"mono small"));
    const target=byId.get(edit.reverted_edit_id);
    const operation={set_label:t`Klasse: ${className(edit.label)}`,add_event:t`Ereignis: ${className(edit.label)}`,delete_event:t("Ereignis gelöscht"),revert:target?.operation==="revert"?t("Wiederhergestellt"):t("Rückgängig")}[edit.operation]||edit.operation;
    heading.append(element("span",operation,"small"));row.append(heading);
    // A revert belongs to the task of the change it finally refers to.
    let source=edit;while(source?.operation==="revert")source=byId.get(source.reverted_edit_id);
    row.append(element("p",`${source?.task?t(taskNames[source.task]||source.task):t("Verlauf")}${undoneBy.has(edit.edit_id)?t(" · zurückgenommen"):""}`,"muted small"));
    if(edit.operation!=="revert") {
      const undo=undoneBy.get(edit.edit_id),button=element("button",undo?t("Wiederherstellen"):t("Rückgängig"),"text-button");
      button.disabled=state.mutation;button.addEventListener("click",()=>annotate({operation:"revert",edit_id:(undo||edit).edit_id}).catch(handleError));row.append(button);
    }
    container.append(row);
  }
  if(edits.length>8&&container.dataset.expanded!=="true"){const button=element("button",t`Alle ${edits.length} Änderungen anzeigen`,"text-button small");button.addEventListener("click",()=>{container.dataset.expanded="true";renderHistory();});container.append(button);}
}
async function annotate(payload) {
  if(!state.session||state.mutation)return;
  await mutateAnnotations(post=>post(payload));notice(t("Änderung in der temporären Session gespeichert."));
}
function selectRegion(selection,time) {
  if(!state.session)return;
  const start=Math.max(0,selection.start),end=Math.min(state.session.duration,selection.end);
  if(!Number.isFinite(start)||!Number.isFinite(end)||end<=start)return;
  state.selection={...selection,start,end};state.interval=[start,end];
  // A click keeps its time, so the panel shows the probability where it landed.
  selectTime(time??(start+end)/2,selection.task||state.taskId,true);
}
const modelEvents=task=>state.modelEvents.get(task)||[];
// Without a threshold the server's events apply; a threshold changes only what is shown.
// The overview passes the whole night's data instead of the loaded window.
function displayedEvents(id,{predictions=state.predictions.get(id)||[],events=modelEvents(id)}={}) {
  const task=state.tasks.find(t=>t.id===id),threshold=state.thresholds[id];
  return task?.kind==="event"&&Number.isFinite(threshold)?thresholdEvents(task,predictions,threshold):events;
}
function setThreshold(value) {
  if(value===null)delete state.thresholds[state.taskId];else state.thresholds[state.taskId]=value;
  renderContext();drawTimeline();rememberSession();
}
// Human edits, as opposed to model output.
const isChange=selection=>selection.kind==="label"||selection.kind==="event"&&selection.source!=="model";
function closeSelectionMenu() {show("selection-menu",false);}
function openSelectionMenu({task=state.taskId,time=state.time,target=null,x,y}) {
  if(!state.session||state.mutation)return;
  const selected=state.selection;
  if(!selected||selected.task!==task||time<selected.start||time>=selected.end) {
    const spec=state.tasks.find(t=>t.id===task);
    const hit=target||(spec?selectionAt(spec,state.predictions.get(task)||[],state.annotations,time,null,displayedEvents(task)):null);
    selectRegion(hit||{kind:"interval",task,start:time,end:Math.min(state.session.duration,time+Math.max(spec?.resolution||1,.05))});
  }
  const selection=state.selection;if(!selection)return;
  const spec=state.tasks.find(t=>t.id===selection.task);
  text("selection-menu-summary",`${spec?taskName(spec):t("Auswahl")} · ${formatTime(selection.start,true)}–${formatTime(selection.end,true)}`);
  text("context-edit",isChange(selection)?t("Änderung bearbeiten"):t("Korrigieren"));
  $("context-edit").disabled=!state.tasks.length;
  const changes=selectedCorrections(selection,spec,state.annotations,modelEvents(selection.task));
  show("context-delete",changes.length>0);text("context-delete",changes.length>1?t`${changes.length} Änderungen löschen`:selection.source==="model"?t("Ereignis löschen"):t("Änderung löschen"));
  show("context-delete-prediction",selection.kind==="prediction");show("context-limit",selection.kind==="prediction");
  const menu=$("selection-menu");show("selection-menu");
  menu.style.left=`${Math.max(8,Math.min(x??innerWidth/2,innerWidth-menu.offsetWidth-8))}px`;
  menu.style.top=`${Math.max(8,Math.min(y??innerHeight/2,innerHeight-menu.offsetHeight-8))}px`;
  $("context-edit").focus({preventScroll:true});
}
function setInteractionMode(mode) {
  state.mode=mode;for(const tool of ["pan","select","zoom"])$(`${tool}-tool`).setAttribute("aria-pressed",String(mode===tool));
  text("interaction-hint",{pan:t("Ziehen: verschieben · Scrollen: zoomen · Klick: Zeitpunkt wählen · Rechtsklick: Auswahl bearbeiten"),select:t("Ziehen: Intervall markieren · Scrollen: zoomen · Rechtsklick: Auswahl bearbeiten"),zoom:t("Ziehen: Bereich vergrößern · Scrollen: zoomen · Rechtsklick: Auswahl bearbeiten")}[mode]);drawTimeline();
  sendPlot("mode",{mode});rememberSession();
}
function openCorrection() {
  closeSelectionMenu();
  if(!state.selection||state.mutation||!state.tasks.length)return;
  state.correction={...state.selection};
  const select=$("correction-task");select.replaceChildren();
  for(const task of state.tasks)select.add(new Option(taskName(task),task.id));
  select.value=state.tasks.some(t=>t.id===state.correction.task)?state.correction.task:state.tasks[0].id;
  select.disabled=["event","label","prediction"].includes(state.correction.kind);
  $("correction-start").value=Number(state.correction.start.toFixed(6));$("correction-end").value=Number(state.correction.end.toFixed(6));
  updateCorrectionClasses();show("correction-error",false);updateCorrectionPreview();
  text("correction-title",isChange(state.correction)?t("Änderung bearbeiten"):t("Auswahl korrigieren"));
  $("correction-dialog").showModal();
}
function updateCorrectionClasses() {
  const task=state.tasks.find(t=>t.id===$("correction-task").value),select=$("correction-label");select.replaceChildren();
  for(const label of task?.classes||[])select.add(new Option(className(label),label));
  const previous=task?selectionAt(task,state.predictions.get(task.id)||[],state.annotations,(state.correction.start+state.correction.end)/2,null,displayedEvents(task.id)):null;
  const label=state.correction?.task===task?.id&&state.correction.label?state.correction.label:previous?.label;
  if(task?.classes.includes(label))select.value=label;
}
function dialogRange() {
  const task=state.tasks.find(t=>t.id===$("correction-task").value);
  const start=$("correction-start").valueAsNumber,end=$("correction-end").valueAsNumber;
  return {task,range:correctionRange(task,start,end,state.session.duration)};
}
function updateCorrectionPreview() {
  try {
    const {task,range}=dialogRange();
    text("correction-preview",task.kind==="epoch"?t`${range.count} ${range.count===1?t("Epoche"):t("Epochen")} à ${task.resolution} s: ${formatTime(range.start,true)}–${formatTime(range.end,true)}. Berührte Epochen werden vollständig korrigiert.`:t`Ereignis: ${formatTime(range.start,true)}–${formatTime(range.end,true)} (${Number((range.end-range.start).toFixed(3))} s).`);
    $("apply-correction").disabled=state.mutation;
  } catch(error) {text("correction-preview",t(error.message));$("apply-correction").disabled=true;}
}
function closeCorrection() {if(!state.mutation){$("correction-dialog").close();state.correction=null;}}
async function mutateAnnotations(action) {
  if(!state.session||state.mutation)return;
  const id=state.session.id,generation=state.generation;
  state.mutation=true;renderContext();renderHistory();
  const post=payload=>{
    if(generation!==state.generation)throw new DOMException(t("Die Session wurde gewechselt."),"AbortError");
    return api(`${sessionPath(id)}/annotations`,{method:"POST",json:payload});
  };
  try {return await action(post);}
  finally {
    try {if(generation===state.generation)await refreshAnnotations();}
    finally {state.mutation=false;renderContext();renderHistory();}
  }
}
async function correct(task,range,label,selection,{progress,quiet}={}) {
  // Only events the server knows can be replaced; one shown only through a threshold is just added.
  const event=selection.kind==="event"&&selectedCorrections(selection,task,state.annotations,modelEvents(task.id)).length?selection:null;
  const saved=await mutateAnnotations(post=>saveCorrection({task,range,label,event},post,progress));
  const last=saved?.[saved.length-1];
  selectRegion({kind:task.kind==="epoch"?(range.count===1?"label":"interval"):"event",task:task.id,start:range.start,end:range.end,label,editId:last?.edit_id,eventId:last?.event_id});
  if(!quiet)notice(`${task.kind==="epoch"?t`${range.count} ${range.count===1?t("Epoche"):t("Epochen")} korrigiert`:event?t("Ereignis geändert"):t("Ereignis hinzugefügt")}.`);
}
// Number keys set the n-th class of the selected section and move on, for scoring epoch by epoch.
async function setClass(index) {
  const selected=state.selection,task=state.tasks.find(t=>t.id===selected?.task),label=task?.classes?.[index];
  if(!label||state.mutation)return;
  await correct(task,correctionRange(task,selected.start,selected.end,state.session.duration),label,selected,{quiet:true});
  step(1);
}
// Space accepts the shown class of an epoch as a manual label.
function accept() {
  const selected=state.selection,task=state.tasks.find(t=>t.id===selected?.task);
  if(selected)return task?.kind==="epoch"&&selected.kind==="prediction"?setClass(task.classes.indexOf(selected.label)):step(1);
}
async function applyCorrection() {
  if(!state.correction||state.mutation)return;
  let count=0,total=0;
  try {
    const {task,range}=dialogRange();
    show("correction-error",false);
    for(const control of $("correction-form").elements)control.disabled=true;
    await correct(task,range,$("correction-label").value,state.correction,{progress:(done,all)=>{count=done;total=all;text("apply-correction",t`Speichern ${done}/${all}`);}});
    $("correction-dialog").close();state.correction=null;
  } catch(error) {
    text("correction-error",`${count&&total>1?t`${count} von ${total} Epochen wurden gespeichert. `:""}${errorMessage(error)}`);show("correction-error");
  } finally {
    for(const control of $("correction-form").elements)control.disabled=false;
    $("correction-task").disabled=["event","label","prediction"].includes(state.correction?.kind);
    text("apply-correction",t("Speichern"));if($("correction-dialog").open)updateCorrectionPreview();
  }
}
async function deleteSelectedCorrection() {
  closeSelectionMenu();const selection=state.selection;
  const task=state.tasks.find(t=>t.id===selection?.task),changes=selectedCorrections(selection,task,state.annotations,modelEvents(selection?.task));
  if(!changes.length)return;
  let deleted=0;
  try {await mutateAnnotations(async post=>{for(const operation of changes){await post(operation);deleted++;}});}
  catch(error){if(deleted)throw new Error(t`${deleted} von ${changes.length} Änderungen wurden gelöscht. ${errorMessage(error)}`);throw error;}
  const time=(selection.start+selection.end)/2;
  const next=task?selectionAt(task,state.predictions.get(task.id)||[],state.annotations,time,null,displayedEvents(task.id)):null;
  if(next)selectRegion(next);else selectTime(time,selection.task);
  notice(changes.length>1?t`${changes.length} Änderungen gelöscht.`:t("Änderung gelöscht."));
}

function stopWatchingJob() {state.jobStream?.close();state.jobStream=null;clearTimeout(state.jobTimer);state.jobEpoch++;}
function renderJob(snapshot) {
  state.jobSnapshot = snapshot;
  const states={queued:t("Wartet"),running:t("Läuft"),cancelling:t("Wird abgebrochen"),succeeded:t("Abgeschlossen"),failed:t("Fehlgeschlagen"),cancelled:t("Abgebrochen")};
  const phases={loading:t("Laden"),preprocessing:t("Vorverarbeitung"),inference:t("Inferenz"),postprocessing:t("Nachverarbeitung"),export:t("Export"),import:t("Import")};
  text("job-phase",`${state.job?.type==="export"?t("Export"):state.job?.type==="import"?t("Workspace-Import"):t("Inferenz")} · ${phases[snapshot.phase]||states[snapshot.state]||snapshot.state}`);
  text("job-message",snapshot.message||states[snapshot.state]||"");
  if(Number.isFinite(snapshot.progress))$("job-meter").value=snapshot.progress;else $("job-meter").removeAttribute("value");
  $("cancel-job").disabled=snapshot.state==="cancelling";
  text("inference-state",state.job?.type==="inference"?t`Inferenz: ${states[snapshot.state]||snapshot.state}`:state.tasks.length?t`${state.tasks.length} Ergebnisspuren`:t("Signale bereit"));
}
function watchJob(job) {
  stopWatchingJob();state.job=job;rememberSession();show("job-panel");$("export-start").disabled=true;$("infer-open").disabled=true;
  const epoch=state.jobEpoch,generation=state.generation;let terminal=false;
  const path=`/api/v1/jobs/${encodeURIComponent(job.id)}`;
  async function update(snapshot) {
    if(epoch!==state.jobEpoch||generation!==state.generation||terminal)return;
    renderJob(snapshot);
    if(!["succeeded","failed","cancelled"].includes(snapshot.state))return;
    terminal=true;stopWatchingJob();state.job=null;rememberSession();show("job-panel",false);$("export-start").disabled=false;$("infer-open").disabled=false;
    if(snapshot.state==="failed") {if(job.type==="inference")await refreshTasks();const error=new Error(snapshot.error?.message||t("Der Job ist fehlgeschlagen."));error.code=snapshot.error?.code;error.details=snapshot.error?.details;throw error;}
    if(snapshot.state==="cancelled"){notice(t("Job abgebrochen. Die Session bleibt verfügbar."));if(job.type==="import")text("plot-loading",t("Workspace-Import abgebrochen. Session schließen und bei Bedarf erneut öffnen."));return;}
    if(job.type==="export") await finishExport();
    else if(job.type==="import") {
      const session=await api(sessionPath(state.session.id));
      if(generation!==state.generation)return;
      const title=state.title;await activateSession(session,{title});notice(t("Arbeitsstand wiederhergestellt."));
    } else {
      await refreshTasks();notice(t("Inferenz abgeschlossen."));text("inference-state",t`${state.tasks.length} Ergebnisspuren · Inferenz abgeschlossen`);
    }
  }
  async function poll() {
    if(epoch!==state.jobEpoch||terminal)return;
    try {await update(await api(path));}
    catch(error){if(epoch===state.jobEpoch){if(error.code==="JOB_NOT_FOUND"){terminal=true;stopWatchingJob();state.job=null;rememberSession();show("job-panel",false);$("export-start").disabled=false;$("infer-open").disabled=false;}handleError(error);}}
    if(epoch===state.jobEpoch&&!terminal)state.jobTimer=setTimeout(poll,2000);
  }
  if(window.EventSource) {
    const stream=new EventSource(path+"/events");state.jobStream=stream;
    stream.addEventListener("job_update",event=>{let snapshot;try{snapshot=JSON.parse(event.data);}catch{stream.close();poll();return;}update(snapshot).catch(handleError);});
    stream.addEventListener("job_deleted",()=>{stream.close();stopWatchingJob();state.job=null;show("job-panel",false);$("export-start").disabled=false;$("infer-open").disabled=false;rememberSession();notice(t("Der Job ist nicht mehr verfügbar."),true);});
    stream.onerror=()=>{stream.close();if(epoch===state.jobEpoch&&!terminal){state.jobStream=null;poll();}};
  } else poll();
}
async function startInference(models) {
  if(!state.session||!models.length)return;
  const id=state.session.id,generation=state.generation,signals=state.session.signals||[];
  let channelMap={};
  // Ask only when some input has no match; matched models keep the server's own matching.
  const chosen=models.map(modelId=>state.models.find(model=>model.id===modelId)).filter(Boolean);
  if(chosen.some(model=>!isMatched(model,signals))) {
    const request=await openChannelDialog(chosen,signals,model=>`${taskName(model)} · ${model.name}`);
    if(!request||generation!==state.generation)return;
    models=request.models;channelMap=request.channel_map;
    for(const modelId of Object.keys(channelMap))state.inputIssues.delete(modelId);
    renderInputIssues();
  }
  try {
    const result=await submitCompatibleModels(models,
      selected=>api(`${sessionPath(id)}/inference`,{method:"POST",json:{models:selected,channel_map:Object.fromEntries(Object.entries(channelMap).filter(([modelId])=>selected.includes(modelId)))}}),
      issue=>{state.inputIssues.set(issue.modelId,issue);renderInputIssues();},
      ()=>generation===state.generation);
    if(result.cancelled)return;
    if(result.accepted) {
      watchJob({id:result.accepted.id,type:"inference"});
      if(result.skipped.length)notice(t`Inferenz startet für ${result.models.length} Modelle. ${result.skipped.length} Modelle wegen fehlender Kanalzuordnung übersprungen. Details unter „Kanalzuordnung“.`,true);
    } else {
      text("inference-state",t("Keine passende Kanalzuordnung für die ausgewählten Modelle"));
      notice(t("Keines der ausgewählten Modelle konnte gestartet werden. Die benötigten Eingänge und vorhandenen EDF-Kanäle stehen unter „Kanalzuordnung“. Die Signalansicht bleibt verfügbar."),true);
    }
  } catch(error) {
    if(error.code==="JOB_ALREADY_RUNNING"&&error.details?.job_id)watchJob({id:error.details.job_id,type:"inference"});
    throw error;
  }
}
function renderInputIssues() {
  show("model-input-report",state.inputIssues.size>0);
  const container=$("model-input-issues");container.replaceChildren();
  for(const issue of state.inputIssues.values()) {
    const model=state.models.find(item=>item.id===issue.modelId),row=element("div",undefined,"model-input-issue");
    row.append(element("strong",model?`${taskName(model)} · ${model.name}`:issue.modelId),element("p",t`Keine Zuordnung für: ${issue.channels.join(", ")}`,"small"));
    container.append(row);
  }
  text("model-input-signals",(state.session?.signals||[]).map(signal=>signal.label).join(", "));
}
function openInferenceDialog() {
  const container=$("inference-models");container.replaceChildren();const existing=new Set(state.tasks.map(t=>t.id)),seen=new Set();
  const available=element("details",undefined,"available-signals"),summary=element("summary",t("Vorhandene EDF-Kanäle"));available.append(summary,element("p",(state.session.signals||[]).map(signal=>signal.label).join(", "),"small mono"));container.append(available);
  const updateButton=()=>{$("inference-start").disabled=!container.querySelector("input:checked:not(:disabled)")||Boolean(state.job);};
  for(const model of state.models) {
    if(existing.has(model.task))continue;
    const row=element("div",undefined,"channel-row inference-model-row"),label=element("label"),input=element("input"),issue=state.inputIssues.get(model.id),description=element("span",`${taskName(model)} · ${model.name}`);
    input.type="checkbox";input.value=model.id;input.dataset.task=model.task;input.checked=!issue&&!seen.has(model.task);if(!issue)seen.add(model.task);
    description.append(element("small",t`Benötigte Eingänge: ${model.input_channels.join(", ")}`));
    if(issue)description.append(element("small",t`Nicht zugeordnet: ${issue.channels.join(", ")}`,"input-issue-text"));
    label.append(input,description);row.append(label);container.append(row);
    input.addEventListener("change",()=>{if(input.checked)for(const other of container.querySelectorAll("input"))if(other!==input&&other.dataset.task===input.dataset.task)other.checked=false;updateButton();});
  }
  if(!container.querySelector("input"))container.append(element("p",t("Für alle verfügbaren Aufgaben liegen bereits Ergebnisse vor, oder auf diesem Server sind keine Modelle eingerichtet."),"muted"));
  updateButton();if(!$("inference-dialog").open)$("inference-dialog").showModal();
}
async function importWorkspace(file) {
  if(!file||state.busy)return;state.busy=true;updateOpenButtons();
  try {
    const accepted=await upload("/api/v1/sessions/import",file,"bundle");
    const session=await api(sessionPath(accepted.session_id));
    await activateSession(session,{title:file.name.replace(/\.sleepwalker\.zip$/i,"")});
    watchJob({id:accepted.id,type:"import"});
  } finally {state.busy=false;show("upload-progress",false);updateOpenButtons();}
}
function configureExport() {
  const workspace=$("export-mode").value==="workspace";
  for(const input of $("export-options").querySelectorAll("input")) {input.disabled=workspace;if(workspace)input.checked=true;}
  text("export-note",workspace?t("Enthält die EDF, alle Vorhersagen, Wahrscheinlichkeiten, Metadaten und Änderungen. Kann später wieder geöffnet werden."):t("Ergebnisdatei ohne EDF. Wird auf dem Server erstellt und anschließend heruntergeladen."));
}
function openExport(workspace=false) {
  $("export-mode").value=workspace?"workspace":"results";configureExport();show("export-download",Boolean(state.export?.ready));$("export-start").disabled=Boolean(state.job);$("export-dialog").showModal();
}
async function startExport() {
  if(!state.session||state.job)return;
  $("export-start").disabled=true;show("export-download",false);
  try {
    const mode=$("export-mode").value;
    const include=Object.fromEntries([...$("export-options").querySelectorAll("input")].map(input=>[input.value,input.checked]));
    const accepted=await api(`${sessionPath(state.session.id)}/exports`,{method:"POST",json:{mode,include}});
    state.export={id:accepted.id,job:accepted.job_id,ready:false};watchJob({id:accepted.job_id,type:"export"});text("export-note",t("Export läuft. Du kannst den Dialog schließen und weiter sichten."));
  } catch(error){$("export-start").disabled=false;throw error;}
}
async function finishExport() {
  if(!state.export)return;const id=state.export.id,generation=state.generation;
  const result=await api(`/api/v1/exports/${encodeURIComponent(id)}`);
  if(generation!==state.generation)return;
  if(result.state!=="ready")throw new Error(t("Der Export ist noch nicht zum Download bereit."));
  state.export.ready=true;rememberSession();const link=$("export-download");link.href=`/api/v1/exports/${encodeURIComponent(id)}/download`;link.download=result.mode==="workspace"?"arbeitsstand.sleepwalker.zip":"sleepwalker-ergebnisse.json";
  show("export-download");text("export-note",t("Export fertig. Die Datei wird heruntergeladen; bei Bedarf erneut herunterladen."));link.click();notice(t("Export fertig. Download gestartet."));
}
function closeView(expired=false) {
  closeSelectionMenu();state.selection=null;state.interval=null;state.correction=null;
  if($("correction-dialog").open)$("correction-dialog").close();
  sendPlot("close");stopWatchingJob();state.predictionAbort?.abort();clearTimeout(state.predictionTimer);state.generation++;
  writeStorage(sessionStorage,"sleepwalker.session",null);setSessionURL(null);
  state.session=null;state.tasks=[];state.predictions=new Map();state.modelEvents=new Map();state.overview=new Map();state.annotations={edits:[],labels:[],events:[]};state.job=null;state.export=null;
  setViewer(false);text("study-title",t("Aufzeichnung öffnen"));text("study-meta","");show("job-panel",false);
  for(const dialog of document.querySelectorAll("dialog[open]"))dialog.close();
  renderResume();if(!expired)refreshRecentSessions().catch(handleError);
}
async function deleteSession() {
  if(!state.session)return;$("close-delete").disabled=true;
  try {await api(sessionPath(state.session.id),{method:"DELETE"});forgetSession(state.session.id);closeView();notice(t("Session gelöscht."));}
  finally {$("close-delete").disabled=false;}
}
function renderChannels() {
  const container=$("channel-list");container.replaceChildren();
  for(const [index,item] of state.channelDraft.entries()) {
    const row=element("div",undefined,"channel-row"),label=element("label"),input=element("input"),name=element("span",item.signal.label);
    name.append(element("small",`  ${item.signal.unit} · ${item.signal.sample_rate} Hz`));input.type="checkbox";input.checked=item.checked;input.addEventListener("change",()=>item.checked=input.checked);label.append(input,name);row.append(label);
    for(const [delta,title,caption] of [[-1,t("Kanal nach oben"),"↑"],[1,t("Kanal nach unten"),"↓"]]) {
      const button=element("button",caption);button.title=title;button.setAttribute("aria-label",`${item.signal.label}: ${title}`);button.disabled=index+delta<0||index+delta>=state.channelDraft.length;
      button.addEventListener("click",()=>{const temp=state.channelDraft[index+delta];state.channelDraft[index+delta]=item;state.channelDraft[index]=temp;renderChannels();});row.append(button);
    }
    container.append(row);
  }
}

window.addEventListener("message",event=>{
  if(event.origin!==location.origin||event.source!==$("signal-frame").contentWindow||event.data?.source!=="sleepwalker-plot")return;
  const data=event.data;
  if(data.type==="ready") {if(!state.frameReady){state.frameReady=true;requestPlot();}return;}
  if(data.type==="dismiss"){closeSelectionMenu();return;}
  if(!state.session)return;
  if(data.type==="geometry") {if(Number.isFinite(data.left)&&Number.isFinite(data.right)){timeline.geometry(data.left,data.right);drawTimeline();}return;}
  if(data.type==="status") {
    const status=data.status;if(status.session!==state.session.id||status.view!==state.view)return;
    if(Number.isInteger(status.revision)&&status.revision<state.revision)return;
    if(status.error){show("plot-loading",false);handleError(Object.assign(new Error(status.error),status.expired?{code:"SESSION_NOT_FOUND"}:{}));return;}
    if(status.range){state.plotLoaded=true;show("plot-loading",false);$("signal-frame").style.height=`${status.height}px`;setRange(status.range[0],status.range[1],true);}
  } else if(data.type==="ranging"&&data.session===state.session.id&&data.view===state.view&&Array.isArray(data.range)) {
    previewRange(data.range[0],data.range[1],true);
  } else if(data.type==="range"&&data.session===state.session.id&&data.view===state.view&&Array.isArray(data.range)) {
    setRange(data.range[0],data.range[1]);
  } else if(data.type==="interval"&&data.session===state.session.id&&data.view===state.view&&Array.isArray(data.range)) {
    selectRegion({kind:"interval",task:state.taskId,start:data.range[0],end:data.range[1]});
  } else if(data.type==="context"&&data.session===state.session.id&&data.view===state.view) {
    const rect=$("signal-frame").getBoundingClientRect();openSelectionMenu({time:data.time,x:rect.left+data.x,y:rect.top+data.y});
  } else if(data.type==="selection"&&data.session===state.session.id&&data.view===state.view)selectTime(data.time);
  else if(data.type==="error")notice(t(data.message),true);
});

function updateThemeControl() {
  const dark = document.documentElement.dataset.theme === "dark";
  $("theme-toggle").setAttribute("aria-pressed",String(dark));
  $("theme-toggle").setAttribute("aria-label",t("Dunkler Modus"));
  $("theme-toggle").title = dark ? t("Zum hellen Modus wechseln") : t("Zum dunklen Modus wechseln");
}
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme === "dark" ? "dark" : "light";
  updateThemeControl(); drawTimeline();
  sendPlot("theme",{theme:document.documentElement.dataset.theme});
}
function refreshLanguage() {
  applyTranslations(); updateThemeControl();
  $("language-select").value = language();
  for (const [id, message] of localizedText) $(id).textContent = renderTranslation(message);
  const profile = $("server-profile").value;
  renderProfiles(); $("server-profile").value = profile;
  const selectedModels = new Set([...$("models").querySelectorAll("input:checked")].map(input => input.value));
  renderModels();
  for (const input of $("models").querySelectorAll("input")) input.checked = selectedModels.has(input.value);
  if (state.file) setFile(state.file);
  updateOpenButtons(); renderResume(); renderInputIssues();
  if (state.session) {
    updateTaskOptions(); renderHistory();
    if (state.job && state.jobSnapshot) renderJob(state.jobSnapshot);
    if ($("channels-dialog").open) renderChannels();
    if ($("inference-dialog").open) {
      const selected = new Set([...$("inference-models").querySelectorAll("input:checked")].map(input => input.value));
      // Rebuild its captions without closing the already open dialog.
      openInferenceDialog();
      for (const input of $("inference-models").querySelectorAll("input")) input.checked = selected.has(input.value);
      $("inference-start").disabled = !$("inference-models").querySelector("input:checked:not(:disabled)") || Boolean(state.job);
    }
    if ($("correction-dialog").open && !state.mutation) {
      const taskId = $("correction-task").value, label = $("correction-label").value;
      $("correction-task").replaceChildren(...state.tasks.map(task => new Option(taskName(task),task.id)));
      $("correction-task").value = taskId; updateCorrectionClasses(); $("correction-label").value = label;
      updateCorrectionPreview();
    }
  }
  closeSelectionMenu();
}
applyTranslations();
applyTheme(document.documentElement.dataset.theme);
bind("theme-toggle",() => {
  const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  try {localStorage.setItem("sleepwalker.theme",theme);} catch { /* Storage is optional. */ }
  applyTheme(theme);
});
$("language-select").value = language();
$("language-select").addEventListener("change", () => {setLanguage($("language-select").value); refreshLanguage();});

bind("connect",connect);bind("notice-dismiss",()=>show("notice",false));bind("open-infer",()=>openEDF(true));bind("open-signals",()=>openEDF(false));
$("server-profile").addEventListener("change",()=>$("server-address").value=$("server-profile").value==="current"?location.origin:$("server-profile").value);
$("server-address").value=location.origin;
$("server-address").addEventListener("keydown",event=>{if(event.key==="Enter"){event.preventDefault();connect().catch(handleError);}});
$("edf-file").addEventListener("change",()=>setFile($("edf-file").files[0]));
$("workspace-file").addEventListener("change",()=>importWorkspace($("workspace-file").files[0]).catch(handleError));
$("drop-zone").addEventListener("dragover",event=>{event.preventDefault();$("drop-zone").classList.add("dragging");});
$("drop-zone").addEventListener("dragleave",()=>$("drop-zone").classList.remove("dragging"));
$("drop-zone").addEventListener("drop",event=>{event.preventDefault();$("drop-zone").classList.remove("dragging");if(!state.busy)setFile(event.dataTransfer.files[0]);});
bind("refresh-sessions",refreshRecentSessions);
bind("previous",()=>navigate(-1));bind("next",()=>navigate(1));
$("window-size").addEventListener("change",()=>{const width=$("window-size").value==="all"?state.session.duration:Number($("window-size").value);setRange(state.range[0],state.range[0]+width);});
$("goto-form").addEventListener("submit",event=>{event.preventDefault();const value=$("goto-time").value;if(!/^\d+:[0-5]\d:[0-5]\d(?:\.\d+)?$/.test(value)){notice(t("Zeit als HH:MM:SS eingeben."),true);return;}const [h,m,s]=value.split(":").map(Number);const time=h*3600+m*60+s;if(time>=state.session.duration){notice(t("Der Zeitpunkt liegt außerhalb der Aufnahme."),true);return;}const width=state.range[1]-state.range[0];setRange(time,time+width);selectTime(time);});
bind("time-mode",()=>{state.absolute=!state.absolute;text("time-mode",state.absolute?t("Aufnahmeuhrzeit"):t("Zeit seit Aufnahmebeginn"));renderRange();renderContext();drawTimeline();rememberSession();});
$("task-rows").addEventListener("click",event=>{const row=event.target.closest("[data-task]");if(row)selectTime(state.time,row.dataset.task);});
bind("refresh-annotations",refreshAnnotations);
bind("select-tool",()=>setInteractionMode("select"));bind("pan-tool",()=>setInteractionMode("pan"));bind("zoom-tool",()=>setInteractionMode("zoom"));
$("threshold").addEventListener("input",()=>setThreshold(Number($("threshold").value)));bind("threshold-reset",()=>setThreshold(null));
bind("selection-edit",openCorrection);bind("context-edit",openCorrection);bind("context-delete",deleteSelectedCorrection);
bind("correction-close",closeCorrection);bind("correction-cancel",closeCorrection);
$("correction-form").addEventListener("submit",event=>{event.preventDefault();applyCorrection().catch(handleError);});
$("correction-task").addEventListener("change",()=>{updateCorrectionClasses();updateCorrectionPreview();});
for(const id of ["correction-start","correction-end"])$(id).addEventListener("input",updateCorrectionPreview);
$("correction-dialog").addEventListener("cancel",event=>{if(state.mutation)event.preventDefault();else state.correction=null;});
document.addEventListener("pointerdown",event=>{if(!event.target.closest("#selection-menu"))closeSelectionMenu();});
window.addEventListener("resize",closeSelectionMenu);window.addEventListener("scroll",closeSelectionMenu,true);
document.addEventListener("keydown",event=>{
  const menu=$("selection-menu");if(menu.hidden)return;
  if(event.key==="Escape"){event.preventDefault();closeSelectionMenu();$("timeline").focus();}
  if(["ArrowUp","ArrowDown","Home","End"].includes(event.key)){
    event.preventDefault();const items=[...menu.querySelectorAll('button:not(:disabled):not([hidden])')];
    const index=items.indexOf(document.activeElement),next=event.key==="Home"?0:event.key==="End"?items.length-1:(index+(event.key==="ArrowUp"?-1:1)+items.length)%items.length;items[next]?.focus();
  }
});
$("timeline").addEventListener("keydown",event=>{
  if(state.selection&&(event.key==="ContextMenu"||(event.shiftKey&&event.key==="F10"))){event.preventDefault();const rect=$("timeline").getBoundingClientRect();openSelectionMenu({time:state.time,x:rect.left+126,y:rect.top+20});}
});
bind("channels-open",()=>{
  const signals=state.session.signals||[];const order=[...state.channels,...signals.map(s=>s.id).filter(id=>!state.channels.includes(id))];
  state.channelDraft=order.map(id=>({signal:signals.find(s=>s.id===id),checked:state.channels.includes(id)}));renderChannels();$("channels-dialog").showModal();
});
bind("channels-apply",()=>{const channels=state.channelDraft.filter(s=>s.checked).map(s=>s.signal.id);if(!channels.length)throw new Error(t("Mindestens einen Kanal auswählen."));state.channels=channels;state.plotLoaded=false;$("channels-dialog").close();show("plot-loading");rememberSession();requestPlot();});
bind("infer-open",openInferenceDialog);
bind("inference-start",async()=>{const models=[...$("inference-models").querySelectorAll("input:checked")].map(input=>input.value);if(!models.length)throw new Error(t("Mindestens ein Modell auswählen."));$("inference-dialog").close();await startInference(models);});
bind("cancel-job",async()=>{if(state.job){await api(`/api/v1/jobs/${encodeURIComponent(state.job.id)}/cancel`,{method:"POST"});$("cancel-job").disabled=true;}});
bind("export-open",()=>openExport());bind("workspace-export",()=>openExport(true));bind("export-start",startExport);
$("export-mode").addEventListener("change",configureExport);
for(const id of ["close-open","delete-open"])bind(id,()=>$("close-dialog").showModal());
bind("close-save",()=>{$("close-dialog").close();openExport(true);});
bind("close-keep",()=>{rememberSession();closeView();});bind("close-delete",deleteSession);
bind("help-open",()=>$("help-dialog").showModal());
bind("inspector-toggle",()=>{const hidden=$("viewer").classList.toggle("inspector-hidden");$("inspector-toggle").setAttribute("aria-expanded",String(!hidden));});
const shortcuts={
  ArrowLeft:event=>event.shiftKey?zoom(.5):step(-1),ArrowRight:event=>event.shiftKey?zoom(2):step(1),
  Home:()=>setRange(0,state.range[1]-state.range[0]),End:()=>setRange(state.session.duration-(state.range[1]-state.range[0]),state.session.duration),
  Escape:()=>selectTime(state.time),Enter:openCorrection," ":accept,
  n:event=>jump(event.shiftKey?-1:1),e:event=>jump(event.shiftKey?-1:1,true),Delete:deleteSelectedCorrection,Backspace:deleteSelectedCorrection,
  v:()=>setInteractionMode("pan"),m:()=>setInteractionMode("select"),z:()=>setInteractionMode("zoom"),"?":()=>$("help-dialog").showModal(),
};
document.addEventListener("keydown",event=>{
  if(!state.session||event.defaultPrevented||event.altKey||document.querySelector("dialog[open]")||!$("selection-menu").hidden||event.target.closest("input,select,textarea,summary")||event.target.closest("button")&&["Enter"," "].includes(event.key))return;
  const key=event.key.length===1?event.key.toLowerCase():event.key;
  const action=event.ctrlKey||event.metaKey?{z:()=>undo(event.shiftKey),y:()=>undo(true)}[key]:/^[1-9]$/.test(key)?()=>setClass(key-1):shortcuts[key];
  if(action){event.preventDefault();Promise.resolve(action(event)).catch(handleError);}
});
// Keys pressed in the signal plot work as everywhere else.
$("signal-frame").addEventListener("load",()=>$("signal-frame").contentWindow.addEventListener("keydown",event=>{
  if(event.target.closest?.("input,select,textarea"))return;
  const copy=new KeyboardEvent("keydown",event);document.body.dispatchEvent(copy);if(copy.defaultPrevented)event.preventDefault();
}));
// Clicking or dragging in the overview moves the window there.
const overview=$("overview"),overviewStart=event=>{
  const rect=overview.getBoundingClientRect(),width=state.range[1]-state.range[0];
  return snap((event.clientX-rect.left-timeline.left)/(rect.width-timeline.left-timeline.right)*state.session.duration-width/2);
};
overview.addEventListener("pointerdown",event=>{if(state.session&&event.button===0){overview.setPointerCapture(event.pointerId);const start=overviewStart(event);previewRange(start,start+state.range[1]-state.range[0]);}});
overview.addEventListener("pointermove",event=>{if(overview.hasPointerCapture(event.pointerId)){const start=overviewStart(event);previewRange(start,start+state.range[1]-state.range[0]);}});
overview.addEventListener("pointerup",event=>{if(overview.hasPointerCapture(event.pointerId))showFrom(overviewStart(event));});
new ResizeObserver(()=>{if(state.session)drawTimeline();}).observe(overview);
window.addEventListener("pagehide",()=>{rememberSession();sendPlot("close");state.jobStream?.close();});
setInterval(()=>{if(state.session&&document.visibilityState==="visible")requestPlot("heartbeat");},45000);
document.addEventListener("visibilitychange",()=>{if(state.session&&document.visibilityState==="visible"){requestPlot();refreshAnnotations().catch(handleError);}});
window.addEventListener("storage",event=>{if(event.key===recentKey&&!state.session)refreshRecentSessions().catch(handleError);});
window.addEventListener("pageshow",event=>{if(event.persisted&&state.session){state.plotLoaded=false;requestPlot();refreshAnnotations().catch(handleError);}});
renderProfiles();updateOpenButtons();renderResume();startUI().catch(handleError);
