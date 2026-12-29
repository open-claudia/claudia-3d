// test helper: read the frame back (software WebGPU can't present to a canvas)
const cache={};
export async function shot(T,r,draw,w,h,q=.92,flip=false){let rt=cache[w+'x'+h]??=new T.RenderTarget(w,h,{samples:4});
const o=r.getOutputRenderTarget();r.setOutputRenderTarget(rt);await draw();r.setOutputRenderTarget(o);
const p=await r.readRenderTargetPixelsAsync(rt,0,0,w,h);const c=document.createElement('canvas');c.width=w;c.height=h;const x=c.getContext('2d'),d=x.createImageData(w,h);
const st=Math.ceil(w*4/256)*256;for(let y=0;y<h;y++){const s=p.length>=st*(h-1)+w*4&&p.length!==w*h*4?y*st:y*w*4;d.data.set(p.subarray(s,s+w*4),(flip?h-1-y:y)*w*4)}for(let i=3;i<d.data.length;i+=4)d.data[i]=255;x.putImageData(d,0,0);return c.toDataURL('image/jpeg',q)}

// ?test: no draw loop; the harness steps the clock and asks for the frames it wants
export function bench(o) {
  const { claudia, THREE, renderer, scene, camera, tick, size, stage, ui } = o;
  Object.assign(window, o, { C: claudia, run: (s, f = 1 / 30) => { for (let t = 0; t < s; t += f) { ui.travel(f); tick(f); } },
    SHOT: async () => { size(); camera.updateMatrixWorld(); return shot(THREE, renderer, () => renderer.render(scene, camera), stage.clientWidth, stage.clientHeight); },
    PAINT: async () => { const u = await SHOT(); stage.style.background = `url(${u}) 0 0/100% 100%`; stage.querySelector('canvas').style.visibility = 'hidden'; await new Promise(r => setTimeout(r, 120)); } });
  document.getElementById('wait').remove(); if (new URLSearchParams(location.search).has('ui')) ui.start(false); else { document.getElementById('panel').remove(); document.getElementById('head').remove(); document.getElementById('view').remove(); stage.style.inset = 0; size(); }
  window.READY = 1;
}
