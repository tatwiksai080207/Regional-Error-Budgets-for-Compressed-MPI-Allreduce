from pathlib import Path
from csv import DictReader
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph
import pypdfium2 as pdf

D=Path('experiments/window_budget')
O=Path('paper'); O.mkdir(parents=True, exist_ok=True)
dest=O/'BT2024200_hZCCL_Regional_Scaling.pdf'
c=Canvas(str(dest),pagesize=(612,792))
c.setTitle('Regional error budgets for compressed MPI Allreduce')
c.setAuthor('Tatwik (BT2024200)')
left,right,w=44,313,255
def para(text,x,y,*,size=9.5,bold=False,center=False,leading=None,width=w,space=5):
    style=ParagraphStyle('p',fontName='Times-Bold' if bold else 'Times-Roman',fontSize=size,
        leading=leading or size*1.19,alignment=TA_CENTER if center else TA_JUSTIFY,textColor=HexColor('#151819'))
    p=Paragraph(text,style); _,h=p.wrap(width,900);p.drawOn(c,x,y-h)
    return y-h-space
def head(s,x,y):
    return para(s,x,y-3,size=10.5,center=True,space=6)
def table(x,y,cols,rows,ws):
    c.setStrokeColor(HexColor('#41474a'))
    width=sum(ws); c.line(x,y,x+width,y);y-=12
    for i,h in enumerate(cols):
        c.setFont('Times-Bold',9.4)
        if i:c.drawRightString(x+sum(ws[:i+1])-3,y,h)
        else:c.drawString(x+2,y,h)
    y-=4;c.line(x,y,x+width,y)
    for row in rows:
        y-=14;c.setFont('Times-Roman',9.6)
        for i,val in enumerate(row):
            if i:c.drawRightString(x+sum(ws[:i+1])-3,y,str(val))
            else:c.drawString(x+2,y,str(val))
    y-=5;c.line(x,y,x+width,y);return y-8
def footer(n):
    c.setFont('Times-Roman',8);c.setFillColor(HexColor('#4a5153'));c.drawCentredString(306,25,str(n));c.setFillColor(HexColor('#151819'))

c.setFont('Times-Roman',22)
c.drawCentredString(306,738,'Regional Error Budgets for Compressed MPI Allreduce')
c.setFont('Times-Roman',15);c.drawCentredString(306,709,'Precision, Message Volume, and Collective Latency')
c.setFont('Times-Roman',11);c.drawCentredString(306,681,'Tatwik')
c.drawCentredString(306,666,'International Institute of Information Technology Bangalore, India')
y=635
attrib=list(DictReader((D/'attribution_summary.csv').open()))
jobs=sorted({r['job'] for r in attrib})
def metric(job, step, policy, key):
    return float(next(r[key] for r in attrib if (r['job'],r['step'],r['policy'])==(job,step,policy)))
steps=['01','24','48']
byte_savings={s:100*(1-metric(jobs[0],s,'split_regional','explicit_wavecs_send_bytes')/
    metric(jobs[0],s,'split_tight','explicit_wavecs_send_bytes')) for s in steps}
profiles=list(DictReader((D/'step48_profile_contrasts.csv').open()))
replays=list(DictReader((D/'step48_network_replay.csv').open()))
cpu_less=sum(float(r['paired_codec_sum_cpu_delta_ms'])<0 for r in profiles)
faster_replay=sum(float(r['regional_change_pct'])<0 for r in replays)
y=para('<i>Abstract.</i> A field-wide error bound can admit large errors in regions with little variation. We extend WaveCS Allreduce to assign a shared quantization scale to adjacent windows and evaluate the resulting accuracy, message volume, and latency. On a Nyx baryon slice, grouping windows met every regional bound and reduced encoded input bytes by 15.0% relative to a single tight scale. On Hurricane Isabel pressure step 48, changing only the group scales reduced explicit send bytes by 3.9%. The smaller trace replayed faster on both node pairs, yet the full reduction ranged from 0.74 ms faster to 2.13 ms slower across five allocations. Regional precision controls accuracy and payload size more reliably than latency.',left,y,bold=True)
y=head('I. INTRODUCTION',left,y)
y=para('MPI Allreduce sums corresponding values across ranks and returns each sum to every participant. Huang et al. reduce communication volume by allowing hZCCL to add blocks in their compressed representation [1]. Vectorized compression further reduces arithmetic overhead [3]. Both message size and codec work therefore matter when choosing the precision of a compressed reduction.',left,y)
y=para('<b>Regional accuracy.</b> Prior work assigns different tolerances to application-defined ranges of interest [4]. A distributed sum introduces a further constraint. Ranks adding a compressed block must agree on its scale. A conservative scale can waste bytes in high-variation regions, while a separate collective for every region can add communication overhead.',left,y)
y=para('<b>Approach.</b> We compare three ways to enforce a regional error limit: one conservative scale, one scale per window, and one scale per contiguous group. We then hold group boundaries and message count fixed to test whether changing precision alone predicts reduction time.',left,y)
y=para('<b>Reproduction baseline.</b> We built the unmodified SC24 artifact [2] with GCC 9. At 8 MiB per rank on two nodes, mean times were 4.35 ms for native MPI, 13.69 ms for C-Coll, and 19.86 ms for hZCCL over five trials after two warmups. These measurements retain the original driver’s repeated-prefix input and absolute codec tolerance.',left,y)
y=para('<b>Research gap and selector.</b> Prior homomorphic codecs and regional error controls do not establish when shared precision or extra collectives minimize end-to-end cost under regional output limits. A dynamic program estimates byte, call and wave costs. Fixed before the holdout, it beat the fastest compliant fixed method in four of nine comparisons across three pressure steps and three allocations; its median penalty was 5.2%. These are snapshots from one storm.',left,y)
print('page1 left end',y)
y=head('II. IMPLEMENTATION AND EXPERIMENTS',right,635)
y=para('<b>Platform and baseline.</b> Ganana uses Xeon E5-2630 v4 processors, Intel MPI 2018, and 40 Gb/s InfiniBand. The four-node sweep uses revision 558ff40 of ZCCL, one rank per node, ten OpenMP threads per rank, block size 36, and absolute tolerance 10<super>-4</super>. Figure 1(a) reports the driver’s mean rank-local time over three timed iterations after one warmup.',right,y)
y=para('<b>Extension.</b> WaveCS encodes 2,048 FP32 values per superblock, adds two encoded blocks, then decodes their sum. We reused those AVX2 kernels and changed the rule that sets the quantization scale. Every participant in a group must use compatible scales for integer addition.',right,y)
y=para('<b>Accuracy contract.</b> Split each rank input into aligned windows of 1 MiB. Let <i>R</i><sub>w</sub> be the maximum minus minimum across ranks within window <i>w</i>. Check absolute output error against 10<super>-4</super> × <i>R</i><sub>w</sub>, using an FP64 sum on every rank. A zero allowance takes the native path. These limits are range-based and chosen for this study.',right,y)
y=para('<b>Four scale policies.</b> Global uses one field-wide range. Tight uses the smallest regional allowance everywhere. Window uses a separate allowance per window. Merged greedily combines adjacent windows while the largest allowance is at most twice the smallest and applies the minimum to the entire group. This rule varies the number of collective calls while keeping each group within its component windows\' budgets.',right,y)
y=para('<b>Codec and MPI tests.</b> The independent codec check encodes and adds two disjoint 8 MiB slices, then decodes and checks all 2,097,152 output values. Encoded input bytes exclude MPI framing and intermediate traffic. The cluster benchmark rotates methods and reports the slowest rank per repetition, including range discovery and agreement. Nyx inputs use disjoint slices per rank.',right,y)
y=para('<b>Controlled profile.</b> At 32 MiB/rank we freeze the adaptive cut at 18 MiB and vary only the scale. Ranges are precomputed. Thread CPU clocks measure encoding, decoding and packed-add work. Time within MPI_Waitall measures completion wait, including peer readiness. We rotate timed and timer-off controls across all trial positions and perform 20 repetitions per method per allocation.',right,y)
y=para('<b>Research artifact.</b> The <a href="https://github.com/tatwiksai080207/Regional-Error-Budgets-for-Compressed-MPI-Allreduce" color="#245878"><u>public GitHub repository</u></a> contains the benchmark and raw trials. Run artifact/reproduce.py to regenerate the timing tables. Codex assisted with benchmarking, analysis, and manuscript preparation.',right,y-8,size=9.1)
print('page1 right end',y)
footer(1);c.showPage()
base=list(DictReader(open('replication_suite/results/repro_exp2_collectives.csv')))
accuracy=list(DictReader(open(D/'local_accuracy.csv')))
oracle=list(DictReader(open(D/'local_oracle.csv')))
cc=['#356891','#b75c30','#36745d']
def graph(x,y,width,height,curves,labels,xticks,yticks,ymax,unit):
    c.setFont('Helvetica',8);c.drawString(x,y+height+8,unit)
    for t in yticks:
        yp=y+height*t/ymax;c.setStrokeColor(HexColor('#d4d7d9'));c.line(x,yp,x+width,yp);c.drawRightString(x-4,yp-2,str(t))
    for i,t in enumerate(xticks):
        xp=x+width*i/(len(xticks)-1);c.drawCentredString(xp,y-12,str(t))
    for idx,seq in enumerate(curves):
        c.setStrokeColor(HexColor(cc[idx]));c.setFillColor(HexColor(cc[idx]));c.setLineWidth(1.5)
        pts=[(x+width*i/(len(seq)-1),y+height*v/ymax) for i,v in enumerate(seq)]
        for a,b in zip(pts,pts[1:]):c.line(*a,*b)
        for a,b in pts:c.circle(a,b,2,fill=1,stroke=0)
        c.setFont('Helvetica',7.8);p=x+idx*width/3;c.drawString(p,y+height+23,labels[idx])
    c.setFillColor(HexColor('#151819'));c.setLineWidth(.65)
c.setFont('Times-Bold',11);c.drawString(left,751,'(a) Four-node collective latency');c.drawString(right,751,'(b) Best measured encoding at each group count')
graph(67,613,212,90,[[float(r['avg_time_us'])/1e6 for r in base if r['experiment']=='SizeScaling' and r['kernel']==str(k)] for k in (0,1,2)],['Native MPI','C-Coll','hZCCL'],[50,100,200,400,600],[0,1,2],2,'Mean time (s)')
fields=['baryon_density','dark_matter_density','CLDHGH_1_1800_3600']
ys=[]
for f in fields:
    numbers=[int(r['min_input_codec_bytes']) for r in oracle if r['field']==f]
    ys.append([100*(1-n/numbers[0]) for n in numbers])
graph(337,613,203,90,ys,['Baryon','Dark matter','Cloud'],range(1,9),[0,5,10,15,20],20,'Bytes saved vs. one tight scale (%)')
c.setFont('Helvetica',8);c.drawCentredString(174,586,'Payload per rank (MiB, categorical spacing)');c.drawCentredString(436,586,'Contiguous scale groups')
y=para('<b>Fig. 1.</b> (a) Mean Allreduce time. (b) Offline minimum encoded bytes for each count of contiguous groups, among 128 eight-window partitions.',left,572,width=255,size=9.0)
y=head('III. EVALUATION',left,y)
y=para('<b>Collective latency.</b> Native MPI led at all five payload sizes in Fig. 1(a). At 600 MiB, hZCCL took 1.67 times as long. Under the regional checks at 64 MiB per rank, Merged led on both baryon slices and Tight led on dark matter (Table II). Changing the field changed which compliant method was fastest.',left,y)
y=para('<b>Accuracy across regions.</b> On baryon, Global met its field-wide bound on every output, yet 760,674 of 2,097,152 sums exceeded their regional allowance (36.3%). Tight, Window, and Merged recorded zero regional exceedances on all three fields. Table I gives the encoded input savings at that accuracy.',left,y)
y=para('<b>TABLE I.</b> Regional failures under Global and input-byte savings under Merged versus Tight.',left,y,size=9.4,center=True)
y=table(left,y,['Field','Failures','Groups','Saving'],[('Nyx baryon','760,674','5','15.0%'),('Nyx dark matter','309,908','3','5.2%'),('CESM cloud','40,995','1','0.0%')],[90,67,47,51])
y=para('<b>Cost of grouping.</b> On baryon, Merged used 2,465,760 encoded bytes in five groups, within 1% of the five-group minimum of 2,442,760 bytes. On cloud, Merged chose a single group. The exhaustive search found a four-group partition that saved 7.9% (Fig. 1b).',left,y)
y=para('<b>TABLE II.</b> Two-node medians (ms), 64 MiB/rank, PBS 35457. hZ-T gives hZCCL the tightest allowance divided by two. B = baryon, D = dark matter. Offsets are in MiB.',left,y,size=9.1,center=True)
y=table(left,y,['Input','MPI','hZ-T','Tight','Window','Merged'],[('B / 0','58.58','143.33','51.67','47.82','45.77'),('B / 128','59.00','140.26','45.93','45.51','43.88'),('D / 0','58.83','179.58','47.34','60.70','55.37'),('D / 128','58.78','179.78','47.72','59.68','56.78')],[43,41,43,41,45,42])
print('page2 left end',y)
y=head('IV. PRECISION AND COMMUNICATION COST',right,565)
# Actual step-48 controlled split: same cuts and call schedule, changed scales.
c.setFont('Times-Bold',8.4)
c.drawString(right,y-3,'Step 48: 32 MiB per rank, two calls, 64 sends')
x0 = right + 62
widths = (106, 82)
for x, width, size in ((x0, widths[0], '18 MiB'), (x0+widths[0], widths[1], '14 MiB')):
    c.setFont('Times-Roman',8)
    c.drawCentredString(x+width/2,y-14,size)
for row, (policy, scales) in enumerate([('Tight', ('Tightest overall','Tightest overall')),
                                      ('Regional', ('Group 1 minimum','Group 2 minimum'))]):
    baseline = y-28-row*15
    c.setFillColor(HexColor('#151819'))
    c.setFont('Times-Bold',8.6)
    c.drawString(right+2,baseline+1,policy)
    x = x0
    for i, (width, scale) in enumerate(zip(widths,scales)):
        c.setFillColor(HexColor('#e8edf0' if row == 0 else ('#ecf4f8','#edf4ed')[i]))
        c.setStrokeColor(HexColor('#566369'))
        c.rect(x,baseline-3,width,13,stroke=1,fill=1)
        c.setFillColor(HexColor('#151819'))
        c.setFont('Times-Roman',8.3)
        c.drawCentredString(x+width/2,baseline+1,scale)
        x += width
y-=54
replay_text=' and '.join(f"{float(r['tight_ms']):.2f} to {float(r['regional_ms']):.2f} ms" for r in replays)
y=para(f'In two initial runs on pressure step 48 [5], regional scales took 3.6% and 2.9% longer. The 3.9% smaller trace replayed at {replay_text} on two node pairs (64 sends, 30 trials per policy).',right,y)
y=para('<b>TABLE III.</b> Median paired differences, regional minus tight. A and B denote node pairs. Wall (ms) uses timers off, codec CPU (CPU-ms) sums workers and ranks, and wait (ms) uses the larger rank total.',right,y,size=9.0,center=True)
y=table(right,y,['Pair / run','Wall','Codec CPU','MPI wait'],[({'35569':'A / 1','35570':'A / 2','35571':'A / 3','35575':'B / 1','35576':'B / 2'}[r['job']],*
    (f"{float(r[k]):+.2f}" for k in ('paired_off_delta_ms','paired_codec_sum_cpu_delta_ms','paired_max_wait_delta_ms')))
    for r in profiles],[58,51,73,73])
y=para('Across five allocations, codec work fell by 1.56–2.13 CPU-ms. The full reduction sped up in three and slowed in two. Smaller sends did not consistently shorten completion wait. A follow-up should timestamp peer-ready-to-send, send posting and completion at both ranks in matched, independently allocated PBS runs, then test whether arrival skew predicts the signed wall-time difference.',right,y,size=9.25)
y=para('<b>Finding.</b> Regional scales met the measured output bounds and reduced message volume. The direction of the latency change varied across allocations. The cause of the initial slowdown remains open.',right,y,size=9.15)
y=head('REFERENCES',right,y)
for ref in ['[1] J. Huang et al., “hZCCL: Accelerating Collective Communication with Co-Designed Homomorphic Compression,” SC24, 2024. doi:10.1109/SC41406.2024.00110.',
'[2] ZCCLorg, ZCCL source, github.com/ZCCLorg/zccl. Frozen SC24 artifact, doi:10.5281/zenodo.13317639.',
'[3] J. Zhou et al., “hZCCL2: Co-Designing Collective Communication with Vectorized Homomorphic Compression,” SC26, 2026.',
'[4] Y. Liu et al., “Understanding Effectiveness of Multi-Error-Bounded Lossy Compression for Preserving Ranges of Interest in Scientific Analysis,” DRBSD-7, 2021.',
'[5] SDRBench, Hurricane Isabel pressure data, huggingface.co/datasets/sdrbench/hurricane-isabel.']:
    y=para(ref,right,y,size=7.9,space=2)
print('page2 right end',y)
footer(2);c.save()
doc=pdf.PdfDocument(dest)
assert len(doc)==2
preview=Path('tmp/pdfs'); preview.mkdir(parents=True,exist_ok=True)
for i,p in enumerate(doc):p.render(scale=1.5).to_pil().save(preview/f'regional_scaling_page{i+1}.png')
