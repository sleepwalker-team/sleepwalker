import {labelColor, labelTextColor, taskLabelColor} from "./colors.js?v=20261118-polish";
export {labelColor};
// Background classes get no row of their own, so only tasks with several real classes expand.
const realClasses=task=>task.classes.filter(label=>label!==task.background_class);
const expandable=task=>realClasses(task).length>1;
// Display-only alternative to the server's events: a block belongs to an event when its most
// likely non-background class reaches the threshold. IDs follow the server's form.
export function thresholdEvents(task, items, threshold) {
  const events = [];
  for (const p of items) {
    const [label, value] = Object.entries(p.probabilities).filter(([name]) => name !== task.background_class).sort((a, b) => b[1] - a[1])[0] || [];
    if (!(value >= threshold)) continue;
    const last = events.at(-1);
    if (last?.label === label && Math.abs(last.end - p.start) < 1e-6) last.end = p.end;
    else events.push({id:`model:${task.id}:${Math.round(p.start * 1000)}`, start:p.start, end:p.end, label});
  }
  return events;
}

export function currentPrediction(task, predictions, time) {
  if (!task) return null;
  if (task.kind === "continuous") {
    let found = null;
    for (const item of predictions) if (item.time <= time && time < item.time + task.resolution && (!found || item.time > found.time)) found = item;
    if (!found) return null;
    const label = Object.entries(found.probabilities).sort((a,b) => b[1] - a[1])[0]?.[0];
    return {...found, label};
  }
  return predictions.find(p => p.start <= time && time < p.end) || null;
}
export function formatTime(seconds, fractional = false) {
  // Round to tenths first, so 82.97 s reads 00:01:23.0 and not 00:01:22.0.
  const t = fractional ? Math.round(Math.max(0, Number(seconds) || 0) * 10) / 10 : Math.max(0, Number(seconds) || 0);
  const hours = Math.floor(t / 3600), minutes = Math.floor(t / 60) % 60, secs = Math.floor(t) % 60;
  return `${String(hours).padStart(2,"0")}:${String(minutes).padStart(2,"0")}:${String(secs).padStart(2,"0")}${fractional && t % 1 > .001 ? (t % 1).toFixed(1).slice(1) : ""}`;
}

// Reallocating a canvas is expensive, so its backing store changes only with its size.
function fit(canvas, width, height) {
  const ratio = window.devicePixelRatio || 1, w = Math.round(width * ratio), h = Math.round(height * ratio);
  if (canvas.width !== w || canvas.height !== h) { canvas.style.height = `${height}px`; canvas.width = w; canvas.height = h; }
  const c = canvas.getContext("2d"); c.setTransform(ratio, 0, 0, ratio, 0, 0); c.clearRect(0, 0, width, height);
  return c;
}
let overviewCache = null;
// The whole recording as a minimap: each task's epochs or events in a thin row, manual changes on top,
// and everything outside the shown window faded.
// The rows are drawn once into a cached bitmap; a pan or zoom only moves the window over it.
export function drawOverview(canvas, {tasks, overview, events, annotations, duration, range, left, right, title, key}) {
  const rows = tasks.filter(task => overview.has(task.id)), width = canvas.clientWidth;
  const height = rows.length ? Math.max(34, rows.length * 8 + 10) : 0;
  canvas.hidden = !rows.length;
  if (!height || !width || !duration) return;
  const c = fit(canvas, width, height), style = getComputedStyle(canvas), color = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
  const xx = time => left + time / duration * (width - left - right), cacheKey = `${key}|${canvas.width}x${canvas.height}|${left}|${right}`;
  if (overviewCache?.key !== cacheKey) {
    const image = document.createElement("canvas"); image.width = canvas.width; image.height = canvas.height;
    const b = image.getContext("2d"), top = (height - rows.length * 8 + 2) / 2; b.scale(canvas.width / width, canvas.height / height);
    const bar = (task, label, start, end, y) => { b.fillStyle = taskLabelColor(task, label); b.fillRect(xx(start), y, Math.max(1, xx(end) - xx(start)), 6); };
    b.textBaseline = "middle"; b.font = "bold 11px Arial, sans-serif"; b.fillStyle = color("--ink", "#262a2c"); b.fillText(title, 12, height / 2, left - 20);
    rows.forEach((task, i) => {
      const y = top + i * 8, {predictions = []} = overview.get(task.id);
      if (task.kind === "epoch") for (const p of predictions) bar(task, p.label, p.start, p.end, y);
      else for (const e of activeModelEvents(events(task.id), annotations)) bar(task, e.label, e.start, e.end, y);
      for (const l of annotations.labels) if (l.task === task.id) bar(task, l.label, l.start, l.start + task.resolution, y);
      for (const e of annotations.events) if (e.task === task.id) bar(task, e.label, e.start, e.end, y);
    });
    overviewCache = {key:cacheKey, image};
  }
  c.drawImage(overviewCache.image, 0, 0, width, height);
  const x0 = xx(range[0]), x1 = Math.max(x0 + 2, xx(range[1]));
  c.globalAlpha = .7; c.fillStyle = color("--subtle-bg", "#f7f7f5");
  c.fillRect(left, 0, x0 - left, height); c.fillRect(x1, 0, width - right - x1, height); c.globalAlpha = 1;
  c.strokeStyle = color("--selection", "#161a1c"); c.lineWidth = 1.5; c.strokeRect(x0, 2, x1 - x0, height - 4);
}

export class Timeline {
  // preview(range) moves the view while a gesture runs; commit(range) settles it, like the signal plot.
  constructor(canvas, {select, interval, toggle, context, preview, commit}) {
    this.canvas = canvas; this.select = select; this.interval = interval; this.toggle = toggle; this.context = context;
    this.preview = preview; this.commit = commit;
    this.left = 126; this.right = 22; this.rows = []; this.data = null; this.drag = null; this.wheelTarget = null; this.wheelTimer = null;
    this.tip = document.createElement("div"); this.tip.className = "timeline-tip"; this.tip.hidden = true; document.body.append(this.tip);
    canvas.addEventListener("pointerleave", () => { this.tip.hidden = true; });
    new ResizeObserver(() => this.draw()).observe(canvas.parentElement);
    canvas.addEventListener("pointerdown", event => {
      if (!this.data || event.button !== 0) return;
      const p = this.position(event), row = this.rows.find(r => p.y >= r.y && p.y <= r.y + r.height);
      if (!row) return;
      if (p.x < this.left) { if (expandable(row.task)) this.toggle(row.task.id); return; }
      this.drag = {x: p.x, current:p.x, row, pan:this.data.mode === "pan", range:[...this.data.range], moved:false};
      canvas.setPointerCapture(event.pointerId);
    });
    canvas.addEventListener("pointermove", event => {
      const p = this.position(event), row = this.rows.find(r => p.y >= r.y && p.y <= r.y + r.height);
      this.tip.hidden = true;
      if (this.drag?.pan) {
        this.drag.current = p.x; this.drag.moved ||= Math.abs(p.x - this.drag.x) > 2;
        if (this.drag.moved) this.preview(this.panned(p.x));
        return;
      }
      if (this.drag) { this.drag.current = p.x; this.draw(); }
      if (!row || p.x < this.left || !this.data) return;
      const time = this.timeAt(p.x);
      const selected = this.hit(row,time);
      const value = selected?.kind === "prediction" ? currentPrediction(row.task, this.data.predictions.get(row.task.id) || [], time)?.probabilities?.[selected.label] : null;
      this.tip.textContent = `${this.data.taskName(row.task)} · ${this.data.timeLabel(time)} · ${selected ? this.data.className(selected.label) + (["label","event"].includes(selected.kind)&&selected.source!=="model"?this.data.t(" · manuell"):"") + (Number.isFinite(value) ? ` · ${Math.round(value * 100)} %` : "") : this.data.t("Keine Vorhersage")}`;
      this.tip.hidden = false;
      Object.assign(this.tip.style, {left:`${Math.min(event.clientX + 14, innerWidth - this.tip.offsetWidth - 8)}px`, top:`${event.clientY + 16}px`});
    });
    canvas.addEventListener("pointerup", event => {
      if (!this.drag) return;
      const {x, row, pan, moved} = this.drag, p = this.position(event);
      if (pan && moved) { const range = this.panned(p.x); this.drag = null; this.commit(range); return; }
      this.drag = null;
      const start = this.timeAt(x), end = this.timeAt(p.x);
      if (!pan && Math.abs(p.x - x) > 5) {
        if (this.data.mode === "zoom") this.commit([Math.min(start,end), Math.max(start,end)]);
        else this.interval(row.task.id, Math.min(start,end), Math.max(start,end));
      }
      else this.select(row.task.id, end, this.hit(row,end));
      this.draw();
    });
    canvas.addEventListener("pointercancel", () => {
      const drag = this.drag; this.drag = null;
      if (drag?.pan && drag.moved) this.commit(this.panned(drag.current, drag)); else this.draw();
    });
    // Same gestures as the signal plot: wheel or pinch zooms around the pointer, horizontal scroll pans.
    canvas.addEventListener("wheel", event => {
      if (!this.data || !this.width) return;
      const p = this.position(event);
      if (p.x < this.left || p.x > this.width - this.right) return;
      event.preventDefault();
      const pair = this.wheelTarget || this.data.range, plotWidth = this.width - this.left - this.right;
      if (!event.ctrlKey && (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY))) {
        const delta = (event.shiftKey ? event.deltaY : event.deltaX) * (pair[1] - pair[0]) / plotWidth;
        this.wheelTarget = [pair[0] + delta, pair[1] + delta];
      } else {
        const units = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? this.canvas.clientHeight : 1;
        const factor = Math.exp(Math.max(-1.5, Math.min(1.5, event.deltaY * units * .002)));
        const anchor = Math.max(0, Math.min(1, (p.x - this.left) / plotWidth));
        const width = (pair[1] - pair[0]) * factor, start = pair[0] + (pair[1] - pair[0] - width) * anchor;
        this.wheelTarget = [start, start + width];
      }
      this.wheelTarget = this.preview(this.wheelTarget);
      clearTimeout(this.wheelTimer);
      this.wheelTimer = setTimeout(() => { const range = this.wheelTarget; this.wheelTarget = null; this.commit(range); }, 90);
    }, {passive:false});
    canvas.addEventListener("contextmenu", event => {
      if (!this.data) return;
      const p = this.position(event), row = this.rows.find(r => p.y >= r.y && p.y <= r.y + r.height);
      if (!row || p.x < this.left || p.x > this.width - this.right) return;
      event.preventDefault();
      const time = this.timeAt(p.x);
      this.context({task:row.task.id, time, target:this.hit(row,time), x:event.clientX, y:event.clientY});
    });
    canvas.addEventListener("keydown", event => {
      if (!this.data || !["ArrowUp","ArrowDown"].includes(event.key)) return;
      event.preventDefault();
      const index = this.data.tasks.findIndex(t => t.id === this.data.taskId);
      const next = Math.max(0, Math.min(this.data.tasks.length - 1, index + (event.key === "ArrowUp" ? -1 : 1)));
      const task = this.data.tasks[next];
      if (task) this.select(task.id, this.data.time, this.hit({task}, this.data.time));
    });
  }
  panned(x, drag = this.drag) {
    const [start, end] = drag.range, seconds = (x - drag.x) * (end - start) / (this.width - this.left - this.right);
    return [start - seconds, end - seconds];
  }
  position(event) { const rect = this.canvas.getBoundingClientRect(); return {x:event.clientX - rect.left,y:event.clientY - rect.top}; }
  hit(row,time) { return selectionAt(row.task,this.data.predictions.get(row.task.id)||[],this.data.annotations,time,row.klass,this.data.modelEvents.get(row.task.id)||[]); }
  timeAt(x) { const [start,end] = this.data.range; return Math.min(end - 1e-6, Math.max(start,start + (x - this.left) / (this.width - this.left - this.right) * (end - start))); }
  update(data) { this.data = data; this.draw(); }
  geometry(left, right) { this.left = left; this.right = right; this.draw(); }
  draw() {
    if (!this.data) return;
    const {tasks, predictions, modelEvents, loading, annotations, expanded, range, time, taskId, selection, timeLabel, taskName, className, t} = this.data;
    this.width = this.canvas.clientWidth;
    if (!this.width) return;
    this.rows = []; let y = 8;
    for (const task of tasks) {
      const classes = expanded.has(task.id) && expandable(task) ? realClasses(task) : [null];
      for (const klass of classes) { this.rows.push({task, klass, y, height:32}); y += 35; }
    }
    const height = Math.max(92, y + 48), c = fit(this.canvas, this.width, height);
    c.font = "11px Arial, sans-serif"; c.textBaseline = "middle";
    const plotWidth = this.width - this.left - this.right;
    const xx = t => this.left + (t - range[0]) / (range[1] - range[0]) * plotWidth;
    const style=getComputedStyle(this.canvas);
    const ink=style.getPropertyValue("--ink").trim()||"#262a2c",muted=style.getPropertyValue("--muted").trim()||"#6e7476";
    const secondary=style.getPropertyValue("--ink-secondary").trim()||"#626a6c",line=style.getPropertyValue("--line").trim()||"#d7d9d8";
    const track=style.getPropertyValue("--track-line").trim()||"#c9cdcb",selectionColor=style.getPropertyValue("--selection").trim()||"#161a1c";
    const cursorColor=style.getPropertyValue("--cursor").trim()||"#687074";
    // Probability in steps of ten, spread to 0.3–1 so that unlikely blocks stay visible.
    const opacity=p=>.3+.7*Math.round(p*10)/10;
    const segment=(task,label,start,end,y,manual=false,alpha=1)=>{
      // Whole pixels: adjacent translucent blocks would otherwise leave light seams.
      const x=Math.round(xx(Math.max(range[0],start))),w=Math.max(1,Math.round(xx(Math.min(range[1],end)))-x);
      if(end<=range[0]||start>=range[1])return;
      const negative=label===task.background_class;
      if(manual)c.clearRect(x,y+5,w,22);
      if(!negative){c.fillStyle=labelColor(label);c.globalAlpha=alpha;c.fillRect(x,y+7,w,16);c.globalAlpha=1;}
      else if(manual){c.strokeStyle=track;c.lineWidth=1;c.beginPath();c.moveTo(x,y+15.5);c.lineTo(x+w,y+15.5);c.stroke();}
      c.fillStyle=negative?ink:labelTextColor(label);
      const caption=className(label);
      if(!negative&&w>c.measureText(caption).width+(manual?28:10)){c.textAlign="center";c.fillText(caption,x+w/2,y+15);c.textAlign="left";}
      if(manual){
        if(w>=18){c.save();c.font="bold 9px Arial, sans-serif";c.fillText("M",x+3,y+15);c.restore();}
        else {c.fillStyle=selectionColor;c.beginPath();c.moveTo(x,y+5);c.lineTo(x+Math.min(5,w),y+5);c.lineTo(x,y+10);c.closePath();c.fill();}
      }
    };
    if (!tasks.length) { c.fillStyle = muted; c.fillText(t("Noch keine Vorhersagen. Modelle können über ‘Modelle’ gestartet werden."),16,27,Math.max(100,this.width-32)); return; }
    for (const row of this.rows) {
      const {task, klass, y} = row;
      const items = predictions.get(task.id) || [];
      const label = klass ? `  ${className(klass)}` : taskName(task);
      c.save(); c.beginPath(); c.rect(10,y,this.left - 18,32); c.clip();
      c.fillStyle = task.id === taskId ? ink : secondary;
      c.fillText((klass || !expandable(task) ? "" : expanded.has(task.id) ? "▾ " : "▸ ") + label,12,y+15); c.restore();
      const baseline=y+(task.kind==="continuous"?25.5:15.5);
      c.strokeStyle=track;c.lineWidth=1;c.beginPath();c.moveTo(this.left,baseline);c.lineTo(this.width-this.right,baseline);c.stroke();
      c.save(); c.beginPath(); c.rect(this.left,y,plotWidth,32); c.clip();
      const visible = items.some(p => (p.end ?? p.time + task.resolution) > range[0] && (p.start ?? p.time) < range[1]);
      if (!klass && !visible && (loading.has(task.id) || task.kind !== "event") && !(task.kind === "continuous" && range[1]-range[0] > 900)) {
        c.fillStyle = muted; c.fillText(t(loading.has(task.id) ? "Vorhersage wird geladen …" : "Keine Vorhersage in diesem Ausschnitt"), this.left + 8, y + 15);
      }
      if (task.kind === "continuous") {
        const labels = klass ? [klass] : realClasses(task);
        for (const cls of labels) {
          c.strokeStyle = taskLabelColor(task,cls); c.lineWidth=cls===task.background_class?1:1.8;
          c.beginPath(); let prev=null;
          for (const point of items) {
            const prob=point.probabilities[cls]; if (!Number.isFinite(prob)) continue;
            const x=xx(point.time), py=y+25-prob*20;
            if (prev === null || point.time-prev > task.resolution*1.5) c.moveTo(x,py); else c.lineTo(x,py);
            prev=point.time;
          }
          c.stroke();
        }
        if (range[1]-range[0] > 900) { c.fillStyle=muted; c.fillText(t("Für kontinuierliche Werte auf höchstens 15 min zoomen"),this.left+8,y+15); }
      } else {
        const active=activeModelEvents(modelEvents.get(task.id)||[],annotations);
        // A set, not a search per block: after a fully scored night this runs for every block on every frame.
        const labelled=new Set(annotations.labels.filter(e=>e.task===task.id).map(e=>Math.round(e.start*1e3)));
        let next=0;
        for (const p of items) {
          if (labelled.has(Math.round(p.start*1e3))) continue;
          // Event tasks show only blocks inside a shown event, in the event's class: a lower
          // threshold reveals more blocks, while opacity still follows each block's probability.
          let label = p.label;
          if (task.kind === "event") {
            while (next < active.length && active[next].end <= p.start + 1e-6) next++;
            if (!active[next] || p.start < active[next].start - 1e-6) continue;
            label = active[next].label;
          }
          if (klass && label !== klass) continue;
          segment(task,label,p.start,p.end,y,false,opacity(p.probabilities[label]));
        }
        // A thin frame shows which blocks form one model event.
        for (const e of active) {
          if (e.end<=range[0] || e.start>=range[1] || (klass && e.label!==klass)) continue;
          const x=xx(e.start),w=xx(e.end)-x;
          c.strokeStyle=labelColor(e.label);c.lineWidth=1;c.strokeRect(x+.5,y+6.5,Math.max(1,w-1),17);
        }
      }
      for (const edit of annotations.labels.filter(e => e.task===task.id)) {
        const end=edit.start+task.resolution;
        if (end<=range[0] || edit.start>=range[1] || (klass && edit.label!==klass)) continue;
        segment(task,edit.label,edit.start,end,y,true);
      }
      for (const event of annotations.events.filter(e => e.task===task.id)) {
        if (event.end<=range[0] || event.start>=range[1] || (klass && event.label!==klass)) continue;
        segment(task,event.label,event.start,event.end,y,true);
      }
      const marked = this.drag && !this.drag.pan && this.drag.row.task.id === task.id && Math.abs(this.drag.current-this.drag.x)>5
        ? {start:this.timeAt(Math.min(this.drag.x,this.drag.current)), end:this.timeAt(Math.max(this.drag.x,this.drag.current)),kind:"interval"}
        : selection?.task===task.id ? selection : null;
      if (marked && (!klass || !marked.label || marked.label===klass)) {
        const x=xx(Math.max(range[0],marked.start)), w=xx(Math.min(range[1],marked.end))-x;
        if(w>0) {c.strokeStyle=selectionColor;c.lineWidth=2;c.setLineDash(marked.kind==="interval"?[4,2]:[]);c.strokeRect(x+1,y+2,Math.max(1,w-2),27);c.setLineDash([]);}
      }
      c.restore();
    }
    if (time>=range[0] && time<=range[1]) {
      c.strokeStyle=cursorColor; c.setLineDash([3,3]); c.beginPath(); c.moveTo(xx(time),0); c.lineTo(xx(time),y+2); c.stroke(); c.setLineDash([]);
    }
    c.strokeStyle=line; c.beginPath(); c.moveTo(this.left,y+9); c.lineTo(this.width-this.right,y+9); c.stroke();
    c.font="10px monospace"; c.fillStyle=muted;
    const ticks=plotWidth<450 ? 2 : 4;
    for(let i=0;i<=ticks;i++) { const t=range[0]+(range[1]-range[0])*i/ticks; c.textAlign=i===0?"left":i===ticks?"right":"center"; c.fillText(timeLabel(t),xx(t),y+28); }
    c.textAlign="left";
  }
}
import {activeModelEvents, selectionAt} from "./corrections.js?v=20261118-polish";

