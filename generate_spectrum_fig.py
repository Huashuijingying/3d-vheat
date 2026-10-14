"""
Generate fig5_spectrum.html from extracted_spectrum_data.npz.
Uses placeholder replacement for clean JS data embedding.
"""
import numpy as np
import json

data = np.load('./paper/figures/extracted_spectrum_data.npz', allow_pickle=True)

def jsarr(arr):
    return json.dumps(arr.round(6).tolist() if hasattr(arr, 'tolist') else float(arr))

radial_centers = data['radial_centers']
radial_mean = data['radial_mean']
hco_radial = data['hco_radial_mean']
post_hco_mean = data['post_hco_radial_mean']

# 2D slice for heatmap
from scipy.ndimage import zoom
dct_slice = data['sample0_slice_d']
if dct_slice.shape != (32, 32):
    dct_slice = zoom(dct_slice.astype(np.float64), (32/dct_slice.shape[0], 32/dct_slice.shape[1]))
dct_min, dct_max = dct_slice.min(), dct_slice.max()
dct_slice_norm = ((dct_slice - dct_min) / (dct_max - dct_min + 1e-8)).tolist()

# Tau values
tau_dict = data['tau_values'].item()
tau_keys = list(tau_dict.keys())
tau_labels = [f"block {k.split('_')[-1]}" for k in tau_keys]
tau_vals = [float(tau_dict[k]['tau']) for k in tau_keys]
tau_dims = [int(tau_dict[k]['hidden_dim']) for k in tau_keys]

# Pre/post normalization for comparison
pre_max = float(radial_mean.max())
pre_norm = (radial_mean / pre_max * 100).tolist()
post_max = float(post_hco_mean.max())
post_norm = (post_hco_mean / post_max * 100).tolist()
hco_norm = hco_radial.tolist()

html = open(__file__.replace('.py', '.html.template')).read() if False else None

template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Figure 5 — DCT Frequency Spectrum Analysis</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<style>
:root{--blue:#3182BD;--green:#31A354;--orange:#E6550D;--purple:#756BB1;--dark:#252525;--mid:#636363}
*{margin:0;padding:0;box-sizing:border-box}
html,body{overflow:hidden;height:100vh}
body{background:#fff;font-family:Arial,Helvetica,sans-serif;width:960px;padding:24px 30px 18px}
.fig-title{font-size:10.5px;font-weight:700;color:var(--dark);margin-bottom:8px;line-height:1.4}
.fig-title span{font-weight:400;font-size:8px;color:var(--mid)}
.row{display:flex;gap:14px;height:320px}
.panel{flex:1;border:0.8px solid #E0E0E0;padding:10px;border-radius:3px;display:flex;flex-direction:column}
.panel .ptitle{font-size:8.5px;font-weight:700;color:var(--dark);margin-bottom:5px;text-align:center;padding-bottom:3px;border-bottom:0.5px solid #EEE}
.panel .chart-wrap{flex:1;position:relative;overflow:hidden}
.panel .chart-wrap canvas{width:100%!important;height:100%!important}
.row2{display:flex;gap:14px;height:320px;margin-top:14px}
.note{font-size:7px;color:#999;text-align:center;margin-top:8px;padding-top:6px;border-top:0.5px solid #EEE}
@media print{@page{size:A4 landscape;margin:0.2in}body{padding:10px 18px;width:auto}}
</style>
</head>
<body>

<div class="fig-title">Figure 5: DCT frequency spectrum analysis of 3D-vHeat. <span>(a) Radially-averaged power spectrum of the Gaussian field voxelization (after 3D DCT) — energy is concentrated at low frequencies, confirming the smooth spatial prior of Gaussian fields. (b) 2D DCT frequency slice of a sample voxel field — DC component (center) dominates. (c) HCO learned decay mask M<sub>c</sub>(omega) versus pre-/post-HCO frequency spectra. (d) Learned decay parameter tau<sub>c</sub> per HeatBlock3D — earlier stages use stronger decay; later stages (at coarser grid) use weaker decay.</span></div>

<div class="row">
  <div class="panel" style="flex:1.15">
    <div class="ptitle">(a) Radial Power Spectrum of Gaussian Field (DCT)</div>
    <div class="chart-wrap"><canvas id="radialSpec"></canvas></div>
  </div>
  <div class="panel" style="flex:0.85">
    <div class="ptitle">(b) 2D DCT Frequency Slice (Mid-Plane)</div>
    <div class="chart-wrap"><canvas id="slice2D" width="280" height="280"></canvas></div>
  </div>
</div>

<div class="row2">
  <div class="panel" style="flex:1.15">
    <div class="ptitle">(c) HCO Decay Mask vs Pre-/Post-HCO Spectrum</div>
    <div class="chart-wrap"><canvas id="hcoEffect"></canvas></div>
  </div>
  <div class="panel" style="flex:0.85">
    <div class="ptitle">(d) Learned tau<sub>c</sub> per HeatBlock3D</div>
    <div class="chart-wrap"><canvas id="tauValues"></canvas></div>
  </div>
</div>

<div class="note">
  Gaussian field sigma=0.05, 32<sup>3</sup> grid. DCT via 3 separable 1D DCT-II transforms. HCO mask M<sub>c</sub>(omega)=0.1+0.9 exp(-tau<sub>c</sub>||omega||<sup>2</sup>).
  Panel (b) center = DC (Omega=0), edges = high frequency. Panel (d) tau values decrease from ~1.9 (stage 1) to ~0.7 (stage 4), indicating the model learns stronger low-pass filtering early and weaker filtering later.
</div>

<script>
const C = __RADIAL_CENTERS__;
const RM = __RADIAL_MEAN__;
const HCO = __HCO_RADIAL__;
const POST = __POST_HCO_NORM__;
const PRE = __PRE_HCO_NORM__;
const DCTSLICE = __DCT_SLICE__;
const TAULABELS = __TAU_LABELS__;
const TAUVALS = __TAU_VALS__;
const TAUDIMS = __TAU_DIMS__;

// (a) Radial spectrum
new Chart(document.getElementById('radialSpec'),{
  type:'bar',animation:false,
  data:{labels:C.map(function(v){return v.toFixed(2)}),
    datasets:[{data:RM,
      backgroundColor:C.map(function(v){return v<0.5?'rgba(49,130,189,0.5)':'rgba(49,130,189,0.12)'}),
      borderColor:'#3182BD',borderWidth:1.5,barPercentage:0.8}]},
  options:{
    responsive:true,maintainAspectRatio:false,
    plugins:{legend:{display:false}},
    scales:{
      x:{title:{display:true,text:'Frequency ||omega|| (rad/sample)',font:{size:8}},ticks:{font:{size:7},maxRotation:0}},
      y:{title:{display:true,text:'Power (log scale)',font:{size:8}},ticks:{font:{size:7}}},
    },
  },
  plugins:[{afterDraw:function(chart){
    var ctx=chart.ctx,meta=chart.getDatasetMeta(0);
    ctx.fillStyle='#3182BD';ctx.font='8px Arial,Helvetica,sans-serif';ctx.textAlign='center';
    ctx.fillText('Low-freq dominant',meta.data[1].x+20,chart.scales.y.getPixelForValue(RM[0])-20);
    ctx.fillText('(smooth spatial prior)',meta.data[1].x+20,chart.scales.y.getPixelForValue(RM[0])-10);
    ctx.strokeStyle='#3182BD';ctx.lineWidth=0.8;ctx.setLineDash([3,2]);
    ctx.beginPath();ctx.moveTo(meta.data[1].x,chart.scales.y.getPixelForValue(RM[0])-30);
    ctx.lineTo(meta.data[1].x,chart.scales.y.getPixelForValue(RM[1]));
    ctx.stroke();ctx.setLineDash([]);
  }}]
});

// (b) 2D frequency slice heatmap
(function(){
  var c=document.getElementById('slice2D');
  var ctx=c.getContext('2d');
  var S=32,pad=18;
  var cellW=(c.width-2*pad)/S,cellH=(c.height-2*pad)/S;
  ctx.fillStyle='#FFFFFF';ctx.fillRect(0,0,c.width,c.height);
  for(var r=0;r<S;r++){
    for(var cl=0;cl<S;cl++){
      var v=DCTSLICE[r][cl];
      var rc=Math.round(240*(1-v)),gc=Math.round(240*(1-v));
      ctx.fillStyle='rgb('+rc+','+gc+',255)';
      ctx.fillRect(pad+cl*cellW,pad+r*cellH,cellW+0.5,cellH+0.5);
    }
  }
  // Crosshair at DC
  ctx.strokeStyle='rgba(255,255,255,0.7)';ctx.lineWidth=1.2;
  ctx.beginPath();ctx.moveTo(pad+S*cellW/2,pad);ctx.lineTo(pad+S*cellW/2,pad+S*cellH);ctx.stroke();
  ctx.beginPath();ctx.moveTo(pad,pad+S*cellH/2);ctx.lineTo(pad+S*cellW,pad+S*cellH/2);ctx.stroke();
  ctx.fillStyle='#333';ctx.font='8px Arial,Helvetica,sans-serif';ctx.textAlign='center';
  ctx.fillText('DC (omega=0)',c.width/2,pad-5);
  ctx.fillText('omega_y',c.width-3,pad+S*cellH/2+3);
  ctx.fillText('omega_x',pad+S*cellW/2,c.height-3);
  // Legend
  var lx=pad,ly=c.height-26,lw=S*cellW,lh=6;
  var grad=ctx.createLinearGradient(lx,0,lx+lw,0);
  grad.addColorStop(0,'rgb(255,255,255)');grad.addColorStop(0.5,'rgb(128,128,255)');grad.addColorStop(1,'rgb(50,50,255)');
  ctx.fillStyle=grad;ctx.fillRect(lx,ly,lw,lh);
  ctx.fillStyle='#666';ctx.font='6px Arial,Helvetica,sans-serif';
  ctx.textAlign='left';ctx.fillText('Low',lx,ly+11);
  ctx.textAlign='right';ctx.fillText('High',lx+lw,ly+11);
})();

// (c) HCO decay mask vs pre/post spectrum
new Chart(document.getElementById('hcoEffect'),{
  type:'line',animation:false,
  data:{labels:C.map(function(v){return v.toFixed(2)}),
    datasets:[
      {label:'Pre-HCO Spectrum',data:PRE,borderColor:'#3182BD',borderWidth:2,pointRadius:0,tension:0.3,borderDash:[4,2]},
      {label:'Post-HCO Spectrum',data:POST,borderColor:'#E6550D',borderWidth:2,pointRadius:0,tension:0.3},
      {label:'HCO Decay Mask',data:HCO,borderColor:'#31A354',borderWidth:2.5,pointRadius:0,tension:0.3,yAxisID:'y1'},
    ]},
  options:{
    responsive:true,maintainAspectRatio:false,
    plugins:{legend:{position:'bottom',labels:{font:{size:8},boxWidth:12,padding:6}}},
    scales:{
      x:{title:{display:true,text:'Frequency ||omega||',font:{size:8}},ticks:{font:{size:7}}},
      y:{title:{display:true,text:'Power (normalized %)',font:{size:8}},ticks:{font:{size:7}},position:'left',min:0},
      y1:{title:{display:true,text:'M(omega) Attenuation',font:{size:8}},ticks:{font:{size:7}},position:'right',grid:{drawOnChartArea:false},min:0,max:1.05},
    },
  },
});

// (d) Tau per stage
new Chart(document.getElementById('tauValues'),{
  type:'bar',animation:false,
  data:{labels:TAULABELS,
    datasets:[{data:TAUVALS,
      backgroundColor:TAUVALS.map(function(v){return v>1.5?'rgba(49,130,189,0.7)':v>1.0?'rgba(49,163,84,0.5)':'rgba(215,180,30,0.5)'}),
      borderColor:TAUVALS.map(function(v){return v>1.5?'#2570A0':v>1.0?'#248F42':'#C0A020'}),
      borderWidth:1.5,barPercentage:0.6}]},
  options:{
    responsive:true,maintainAspectRatio:false,
    plugins:{legend:{display:false}},
    scales:{
      x:{title:{display:true,text:'HeatBlock3D Index',font:{size:8}},ticks:{font:{size:6.5},maxRotation:0}},
      y:{title:{display:true,text:'Learned tau_c',font:{size:8}},ticks:{font:{size:7}},min:0,max:2.6},
    },
  },
  plugins:[{afterDraw:function(chart){
    var ctx=chart.ctx,meta=chart.getDatasetMeta(0);
    ctx.fillStyle='#999';ctx.font='6.5px Arial,Helvetica,sans-serif';ctx.textAlign='center';
    meta.data.forEach(function(bar,i){
      ctx.fillText('dim '+TAUDIMS[i],bar.x,chart.scales.y.getPixelForValue(0.12));
    });
    ctx.fillStyle='#636363';ctx.font='bold 7px Arial,Helvetica,sans-serif';ctx.textAlign='center';
    var positions=[0,2,4,10];
    var names=['Stage 1 (32^3)','Stage 2 (16^3)','Stage 3 (8^3)','Stage 4 (4^3)'];
    positions.forEach(function(si,i){
      if(meta.data[si]){
        ctx.fillText(names[i],meta.data[si].x,chart.scales.y.getPixelForValue(2.52));
      }
    });
  }}]
});

</script>

</body>
</html>"""

replacements = {
    '__RADIAL_CENTERS__': jsarr(radial_centers),
    '__RADIAL_MEAN__': jsarr(radial_mean),
    '__HCO_RADIAL__': jsarr(hco_radial),
    '__POST_HCO_NORM__': jsarr(np.array(post_norm)),
    '__PRE_HCO_NORM__': jsarr(np.array(pre_norm)),
    '__DCT_SLICE__': json.dumps(dct_slice_norm),
    '__TAU_LABELS__': json.dumps(tau_labels),
    '__TAU_VALS__': json.dumps(tau_vals),
    '__TAU_DIMS__': json.dumps(tau_dims),
}

out = template
for k, v in replacements.items():
    out = out.replace(k, v)

with open('./paper/figures/fig5_spectrum.html', 'w') as f:
    f.write(out)

print('Generated fig5_spectrum.html')
print(f'Embedded {sum(len(v) for v in replacements.values())} bytes of data')
