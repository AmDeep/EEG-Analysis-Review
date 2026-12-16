from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE
import json, os
import matplotlib.pyplot as plt
import numpy as np

OUT='/mnt/data/NonLaser_Pain_Statistical_Analysis_Report.docx'
ASSET='/mnt/data/nonlaser_report_assets'
os.makedirs(ASSET, exist_ok=True)

# ----- Figures -----
models=[
 ('Mean baseline',2.283),('EEG Ridge',2.243),('EEG MLP',2.233),
 ('Paired EEG Ridge',2.244),('Paired EEG spline',2.247),
 ('EEG + physiology',2.263),('Multimodal spline',2.269)
]
fig, ax = plt.subplots(figsize=(8.5,3.8))
labels=[x[0] for x in models]
vals=[x[1] for x in models]
ax.bar(range(len(vals)), vals)
ax.set_xticks(range(len(vals)), labels, rotation=25, ha='right')
ax.set_ylabel('MAE (NRS points; lower is better)')
ax.set_title('Gozzi non-laser held-out benchmark (2,220 test events; 24 held-out participants)')
ax.grid(axis='y', alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(ASSET,'model_mae.png'), dpi=180)
plt.close(fig)

bands=['0–2','3–4','5–6','7–10']
actual=[0.809,3.479,5.462,7.662]
pred=[3.363,3.323,3.401,3.512]
fig, ax=plt.subplots(figsize=(7.8,3.6))
x=np.arange(4)
ax.plot(x, actual, marker='o', linewidth=2, label='Observed NRS')
ax.plot(x, pred, marker='s', linewidth=2, label='EEG Ridge prediction')
ax.set_xticks(x,bands)
ax.set_xlabel('Observed pain band')
ax.set_ylabel('Mean pain score')
ax.set_title('Pain-intensity calibration: prediction range collapses toward the mean')
ax.legend(frameon=False)
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(ASSET,'pain_band_calibration.png'), dpi=180)
plt.close(fig)

hfs=np.array([5,9,9,6,7,9,9,7,7,9,7,9,7,7,5,10], dtype=float)
pin=np.array([2,4,5,2,3,3,5,3,2,4,2,5,2,3,2,5], dtype=float)
fig, ax=plt.subplots(figsize=(5.5,4.1))
ax.scatter(pin,hfs,s=48)
ax.set_xlabel('Pinprick pain NRS')
ax.set_ylabel('HFS pain NRS')
ax.set_title('NEMAR nm001197: paired participant ratings (n=16)')
ax.set_xlim(1.5,5.5); ax.set_ylim(4.5,10.5)
ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(ASSET,'nemar_pain_ratings.png'), dpi=180)
plt.close(fig)

# ----- Document helpers -----
doc=Document()
sec=doc.sections[0]
sec.top_margin=Inches(.62); sec.bottom_margin=Inches(.62)
sec.left_margin=Inches(.72); sec.right_margin=Inches(.72)
sec.header_distance=Inches(.28); sec.footer_distance=Inches(.28)

# Theme defaults
styles=doc.styles
styles['Normal'].font.name='Arial'
styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial')
styles['Normal'].font.size=Pt(9)
styles['Normal'].font.color.rgb=RGBColor(37,49,63)
styles['Normal'].paragraph_format.space_after=Pt(4)
styles['Normal'].paragraph_format.line_spacing=1.08
for name,size,color in [('Title',26,'17365D'),('Heading 1',16,'17365D'),('Heading 2',12,'1F4E79'),('Heading 3',10,'4472C4')]:
    s=styles[name]
    s.font.name='Arial'; s._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial')
    s.font.size=Pt(size); s.font.bold=True; s.font.color.rgb=RGBColor.from_string(color)
    s.paragraph_format.space_before=Pt(9); s.paragraph_format.space_after=Pt(4)

# Header/footer
header=sec.header.paragraphs[0]
header.text='NON-LASER PAIN INTENSITY  |  EEG SIGNAL AND FORMULA VALIDATION'
header.alignment=WD_ALIGN_PARAGRAPH.RIGHT
for r in header.runs:
    r.font.name='Arial'; r.font.size=Pt(7); r.font.bold=True; r.font.color.rgb=RGBColor(95,112,130)
footer=sec.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
rr=footer.add_run('Research analysis • 16 December 2026     |     Page ')
rr.font.size=Pt(7); rr.font.color.rgb=RGBColor(110,120,130)
fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); footer._p.append(fld)

NAVY='17365D'; BLUE='1F4E79'; LIGHT='D9EAF7'; PALE='EFF4F8'; GREY='E8EDF2'; GOLD='FFF2CC'; RED='FCE4D6'

def shade(cell, fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=tcPr.find(qn('w:shd'))
    if shd is None: shd=OxmlElement('w:shd'); tcPr.append(shd)
    shd.set(qn('w:fill'), fill)

def set_cell_text(cell, text, bold=False, color='25313F', size=8, align=None):
    cell.text=''
    p=cell.paragraphs[0]
    p.paragraph_format.space_after=Pt(0); p.paragraph_format.space_before=Pt(0); p.paragraph_format.line_spacing=1.0
    if align is not None: p.alignment=align
    run=p.add_run(str(text) if text is not None else '')
    run.font.name='Arial'; run._element.rPr.rFonts.set(qn('w:eastAsia'),'Arial')
    run.font.size=Pt(size); run.font.bold=bold; run.font.color.rgb=RGBColor.from_string(color)
    cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER

def set_cell_margins(cell, top=55, start=75, bottom=55, end=75):
    tc=cell._tc; tcPr=tc.get_or_add_tcPr(); tcMar=tcPr.first_child_found_in('w:tcMar')
    if tcMar is None: tcMar=OxmlElement('w:tcMar'); tcPr.append(tcMar)
    for m,v in [('top',top),('start',start),('bottom',bottom),('end',end)]:
        node=tcMar.find(qn('w:'+m))
        if node is None: node=OxmlElement('w:'+m); tcMar.append(node)
        node.set(qn('w:w'),str(v)); node.set(qn('w:type'),'dxa')

def set_repeat_table_header(row):
    trPr=row._tr.get_or_add_trPr(); tblHeader=OxmlElement('w:tblHeader'); tblHeader.set(qn('w:val'),'true'); trPr.append(tblHeader)

def table(headers, rows, widths=None, font_size=7.8, header_size=8, repeat=True):
    t=doc.add_table(rows=1, cols=len(headers))
    t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    t.style='Table Grid'
    hdr=t.rows[0]; set_repeat_table_header(hdr)
    for j,h in enumerate(headers):
        set_cell_text(hdr.cells[j],h,True,'FFFFFF',header_size,WD_ALIGN_PARAGRAPH.CENTER)
        shade(hdr.cells[j],NAVY); set_cell_margins(hdr.cells[j])
        if widths: hdr.cells[j].width=Inches(widths[j])
    for ri,row in enumerate(rows):
        tr=t.add_row()
        trPr=tr._tr.get_or_add_trPr()
        cant=OxmlElement('w:cantSplit')
        trPr.append(cant)
        cells=tr.cells
        for j,v in enumerate(row):
            set_cell_text(cells[j],v,False,'25313F',font_size)
            shade(cells[j], 'FFFFFF' if ri%2==0 else 'F4F7FA')
            set_cell_margins(cells[j])
            if widths: cells[j].width=Inches(widths[j])
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t

def para(text='', style=None, bold_prefix=None):
    p=doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        p.add_run(bold_prefix).bold=True; p.add_run(text[len(bold_prefix):])
    else: p.add_run(text)
    return p

def bullet(text):
    p=doc.add_paragraph(style='List Bullet'); p.paragraph_format.space_after=Pt(2); p.add_run(text); return p

def callout(title, body, color=LIGHT):
    t=doc.add_table(rows=1, cols=1); t.alignment=WD_TABLE_ALIGNMENT.CENTER
    c=t.cell(0,0); shade(c,color); set_cell_margins(c,110,140,110,140)
    c.text=''; p=c.paragraphs[0]; p.paragraph_format.space_after=Pt(3)
    r=p.add_run(title); r.bold=True; r.font.size=Pt(10); r.font.color.rgb=RGBColor.from_string(NAVY)
    p2=c.add_paragraph(body); p2.paragraph_format.space_after=Pt(0); p2.paragraph_format.line_spacing=1.0
    for r in p2.runs: r.font.size=Pt(8.5); r.font.color.rgb=RGBColor(37,49,63)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)

def add_picture(path, width=6.4, caption=None):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path,width=Inches(width))
    if caption:
        c=doc.add_paragraph(caption); c.alignment=WD_ALIGN_PARAGRAPH.CENTER
        for r in c.runs: r.italic=True; r.font.size=Pt(7); r.font.color.rgb=RGBColor(90,100,110)

def page(): doc.add_page_break()

# ----- Cover -----
p=doc.add_paragraph(); p.paragraph_format.space_before=Pt(72); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run('NON-LASER PAIN-INTENSITY\nDATASET AND EEG FORMULA\nVALIDATION'); r.font.name='Arial'; r.font.size=Pt(25); r.font.bold=True; r.font.color.rgb=RGBColor.from_string(NAVY)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(12)
r=p.add_run('Signal associations • score trends • formula benchmarking • dataset audit'); r.font.size=Pt(12); r.font.color.rgb=RGBColor.from_string(BLUE)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(18)
r=p.add_run('Analysis cut-off: 16 December 2026'); r.font.size=Pt(10); r.font.bold=True
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(30)
r=p.add_run('Evidence-constrained analysis of all inventoried non-laser pain sources and available signal/label data'); r.font.size=Pt(9); r.font.italic=True; r.font.color.rgb=RGBColor(90,100,110)
callout('Main conclusion', 'The available non-laser EEG feature table shows only marginal EEG-to-NRS predictive signal. The 342-formula search does not materially beat a mean baseline, predictions collapse toward the population mean, and no single universal EEG-only pain-intensity equation is validated. A second non-laser EEG cohort has participant-level labels but its raw EEG has not yet been extracted and aligned.', GOLD)
para('Prepared as a research validation report. Results distinguish executed calculations, carried-forward analyses, source metadata, and work that remains unrun. No missing EEG features or pain scores have been fabricated.')
page()

# ----- Executive summary -----
doc.add_heading('1. Executive summary', level=1)
para('This report covers the non-laser pain-intensity sources in the project inventory, the non-laser EEG feature data already available in the workspace, the participant-level rating table newly analysed from NEMAR nm001197, and the complete formula catalogue (F00–F39) plus the separate legacy 342-specification nonlinear search.')
summary_rows=[
 ['Primary EEG feature dataset','Gozzi et al. 2024; 11,121 retained pain-event observations from 116 participants; NRS 0–10.'],
 ['Held-out test','2,220 pain-event observations from 24 participants not used for development.'],
 ['Best available EEG-only result','MLP: MAE 2.233, RMSE 2.588, R² 0.017, Pearson r 0.158.'],
 ['Baseline comparison','Mean baseline MAE 2.283; MLP improvement only 0.050 NRS points. Prediction SD 0.298 vs observed NRS SD 2.611.'],
 ['342-formula search','Nested selector MAE 2.2023 vs mean baseline 2.2101; R² -0.0115; Pearson r 0.0173; bootstrap MAE-difference CI includes zero.'],
 ['Second non-laser EEG cohort','NEMAR nm001197: n=16, 64-channel EEG recorded pre/post HFS, participant-level HFS and pinprick NRS. Its participant table was analysed; EEG features were not extracted.'],
 ['Formula status','40 registered formula IDs; 342 mathematically expanded specifications in a separate run. Most catalogue formulas have no standalone score benchmark on the available non-laser data.']
]
table(['Area','Finding'],summary_rows,[1.65,5.7],8.2)
callout('Interpretation', 'The models detect, at most, a weak association with reported pain. The central failure is poor dynamic range and calibration: low pain is overestimated and high pain is markedly underestimated. This is not repaired by increasing the number of nonlinear transforms.', RED)
doc.add_heading('1.1 Evidence labels used in this report', level=2)
for x in [
 'Executed on data: statistics calculated from a real local EEG feature table or a real participant-level pain-rating table.',
 'Carried forward: numeric results from earlier documented project runs; reported with their original split and limitations.',
 'Metadata-only: dataset design and field availability verified, but individual signal/label rows were not processed.',
 'Not run: no aligned EEG predictor matrix and pain-intensity target were available to fit the formula honestly.'
]: bullet(x)

# ----- Scope/methods -----
doc.add_heading('2. Scope, dataset audit and statistical methods', level=1)
para('The intended target is subjective pain intensity (preferably observed NRS 0–10, or a separately modelled study-specific pain scale). Physical stimulus dose, pain threshold, pain sensitivity, clinical diagnosis, a binary pain/control label, PIPP, LMS, CoVAS and retrospective questionnaire scores are not interchangeable targets. They are retained as distinct outcomes and are never pooled into a common NRS regression target.')
doc.add_heading('2.1 EEG-only predictor discipline', level=2)
for x in [
 'Only EEG-derived features may enter an EEG-only score. Age, diagnosis, physical stimulus current/temperature, EDA/GSR, ECG, EMG, facial expression, questionnaires and IDs are not score predictors.',
 'Participant IDs are used only for grouped validation and participant-level uncertainty.',
 'A condition-level or retrospective label must not be copied onto multiple EEG epochs unless the study protocol explicitly supports that mapping.',
 'Event-locked ERP models require stimulus-locked epochs with a verified one-to-one match between each ERP feature row and the rating for that same event.',
 'Clinical, neonatal and adult experimental cohorts must remain separate unless scale harmonization and transportability are explicitly studied.'
]: bullet(x)
doc.add_heading('2.2 Gozzi feature-table audit', level=2)
rows=[
 ['Rows in supplied Trials.pkl','22,428'],['Participant IDs in supplied table','117'],['Unique participant-area-block-trial keys','11,214'],['Rows per key','Two paired physiology rows'],['Quarantined participant','CRPP_128; duplicated physiological vectors'],['Retained pain-event observations','11,121'],['Retained participants','116'],['Development partition','8,901 observations / 92 participants'],['Held-out test partition','2,220 observations / 24 participants']
]
table(['Audit item','Result'],rows,[3.0,4.35],8.0)
para('The paired pain=0 rows encode baseline physiology, not a zero pain rating. The event rows are selected/paired as pain events; baseline and event physiology are joined using participant, area, block and trial keys. The later held-out run quarantined CRPP_128. The older 342-formula run used a different row aggregation and split; its metrics must not be pooled with the later run.')
para('The feature release contains precomputed EEG summary features (band power, relative band power, peak-frequency and entropy/statistical descriptors). This run did not reprocess raw waveforms, harmonize acquisition montage/filter/window metadata across datasets, or extract new ERP/connectivity features. The release has observed NRS ratings but no physical stimulus-intensity field in the supplied feature table.')

# ----- Gozzi results -----
doc.add_heading('3. Gozzi non-laser EEG-to-NRS results', level=1)
para('All results below use the same held-out test set: 2,220 event observations from 24 participants completely held out from model development.')
models_table=[
 ['Training-mean baseline','2.283','2.633','-0.017','—','0.000'],
 ['EEG-only Ridge','2.243','2.594','0.012','0.153','0.307'],
 ['EEG-only MLP','2.233','2.588','0.017','0.158','0.298'],
 ['Paired-baseline EEG Ridge','2.244','2.599','0.009','0.133','0.402'],
 ['Paired-baseline EEG spline + Ridge','2.247','2.600','0.008','0.134','0.360'],
 ['Multimodal Ridge (EEG + EDA/physiology)','2.263','2.635','-0.018','0.162','0.946'],
 ['Multimodal spline + Ridge','2.269','2.634','-0.018','0.166','0.956']
]
table(['Model','MAE','RMSE','R²','Pearson r','Prediction SD'],models_table,[2.7,.75,.75,.65,.9,1.0],7.6)
para('The two multimodal rows are diagnostic comparators only. They do not constitute EEG-only formula performance. The MLP lowers MAE by about 0.050 points versus the mean baseline; Ridge lowers it by about 0.040 points. Such differences, combined with low correlations and compressed predictions, are not evidence of a useful intensity scale.')
add_picture(os.path.join(ASSET,'model_mae.png'),6.6,'Figure 1. Lower MAE is better, but the best EEG-only model improves the mean baseline by only 0.05 NRS points.')
doc.add_heading('3.1 Prediction dynamic range', level=2)
range_rows=[
 ['Observed NRS','2.611','—'],
 ['EEG Ridge predictions','0.307','2.410–4.790'],
 ['EEG MLP predictions','0.298','2.687–4.548']
]
table(['Series','Standard deviation','Prediction range'],range_rows,[2.3,1.7,2.4],8.0)
para('The models use only a small portion of the available 0–10 scale. This regression-to-the-mean behaviour is a major calibration defect and is not solved by score clipping or by modelling residual variance alone.')

# ----- Trends -----
doc.add_heading('4. Pain-score trends and calibration error', level=1)
para('The held-out Ridge model was grouped by the observed NRS band. In the table below, the signed residual is defined as observed NRS minus predicted NRS; a negative value means overestimation, and a positive value means underestimation.')
cal_rows=[
 ['0–2','1,055','0.809','3.363','-2.555','2.555','0.720'],
 ['3–4','487','3.479','3.323','+0.157','0.513','0.345'],
 ['5–6','373','5.462','3.401','+2.062','2.062','0.288'],
 ['7–10','305','7.662','3.512','+4.150','4.150','0.564']
]
table(['Observed NRS band','n','Observed mean','Ridge predicted','Observed − predicted','MAE','Residual variance'],cal_rows,[1.05,.55,.85,.9,1.12,.65,.85],7.2)
add_picture(os.path.join(ASSET,'pain_band_calibration.png'),6.4,'Figure 2. Mean Ridge predictions remain around 3.3–3.5 while mean observed NRS rises across bands.')
para('At NRS 0–2, the model overestimates by approximately 2.56 points. At NRS 7–10, it underestimates by approximately 4.15 points. The score barely changes as actual pain increases. This is the clearest reason that the current formula outputs do not match the pain-intensity trend.')

# ----- Heteroscedasticity -----
doc.add_heading('5. Residual variance and heteroscedasticity', level=1)
para('The residual variance is non-constant across pain levels. Row-level tests are included as diagnostics; because observations are clustered within people, their nominal p-values should not be interpreted as independent-trial population inference.')
het_rows=[
 ['Ridge','BP-style e² ~ observed NRS','LM=144.47; R²=0.065','2.81 × 10⁻³³'],
 ['Ridge','BP-style e² ~ fitted score','LM=58.72; R²=0.026','1.81 × 10⁻¹⁴'],
 ['Ridge','Brown–Forsythe across four NRS bands','F(3,2216)=60.06','2.52 × 10⁻³⁷'],
 ['MLP','BP-style e² ~ observed NRS','LM=194.49; R²=0.088','3.33 × 10⁻⁴⁴'],
 ['MLP','BP-style e² ~ fitted score','LM=57.10; R²=0.026','4.14 × 10⁻¹⁴'],
 ['MLP','Brown–Forsythe across four NRS bands','F(3,2216)=62.02','1.68 × 10⁻³⁸']
]
table(['Model','Test','Statistic','Nominal p-value'],het_rows,[.65,2.7,1.7,1.4],7.6)
para('The Ridge residual variances by band were 0.720, 0.345, 0.288 and 0.564 for NRS 0–2, 3–4, 5–6 and 7–10 respectively. The pattern is U-shaped, not monotonically increasing.')
boot_rows=[
 ['Ridge','High/low residual variance ratio','0.783','0.577–1.091','CI crosses 1'],
 ['Ridge','Within-person slope of e² vs NRS','1.140','0.023–2.308','Positive interval; modest within-person trend'],
 ['MLP','High/low residual variance ratio','0.786','0.578–1.102','CI crosses 1'],
 ['MLP','Within-person slope of e² vs NRS','1.241','0.148–2.476','Positive interval; modest within-person trend']
]
table(['Model','Bootstrap diagnostic','Estimate','95% participant-cluster CI','Interpretation'],boot_rows,[.6,2.3,.75,1.65,1.5],7.4)
para('Bootstrap method: 2,000 resamples of the 24 held-out participants, resampling participant clusters with all their observations kept together. The high/low variance-ratio intervals cross 1.0; a monotone population increase in residual variance is therefore not established. The within-person squared-error slopes are positive, but the score-calibration failure remains much larger than this variance detail.')

# ----- 342 formula analysis -----
doc.add_heading('6. Full legacy 342-formula comparison', level=1)
para('A separate run evaluated 342 EEG-only Ridge formula specifications using 11 mathematical transformation families across combinations of delta, theta, alpha, beta and gamma band powers, plus composite EEG feature blocks. It used five participant-grouped outer folds and three participant-grouped inner folds, with Ridge alpha fixed at 10 for the primary nested selection.')
perf342=[
 ['Training-mean baseline','2.2101','2.6342','-0.0114','—','0.0936'],
 ['Nested 342-formula selector','2.2023','2.6343','-0.0115','0.0173','0.3298']
]
table(['Model','MAE','RMSE','R²','Pearson r','Prediction SD'],perf342,[2.6,.8,.8,.7,1.0,1.0],7.8)
para('The nested selector improves MAE by 0.0079 NRS points, while RMSE is essentially unchanged and R² remains negative. Spearman rho was 0.0132 and calibration slope 0.1376. Participant-cluster bootstrap estimated the model-minus-baseline MAE difference as −0.0053 with 95% CI [−0.0290, 0.0191], including zero; the estimated probability of an improvement was 0.672. This is not a reliable pain-score improvement.')
para('The best fixed-alpha candidate in the exploratory screen was theta + alpha signed fractional-power, with MAE 2.1850, RMSE 2.6227, R² −0.0026, Pearson r 0.0631 and Spearman rho 0.0457. This is a best-of-342 minimum selected from the same data and is selection-optimistic, not the nested validation estimate.')

family_rows=[
 ['Log-linear','Ridge over standardized log band powers'],
 ['Polynomial degree 2','Squares and pairwise interactions'],
 ['Polynomial degree 3','Cubic terms and cross-band interactions'],
 ['Exponential / inverse exponential','Clipped exp(z) and exp(−z) bases'],
 ['Exponential interactions','Exponential transforms of pairwise band sums'],
 ['Sigmoid / saturation','tanh, logistic sigmoid and z/√(1+z²)'],
 ['Signed fractional powers','sign(z)√|z|, sign(z)|z|^1.5, z|z|'],
 ['Reciprocal / saturation','1/(1+|z|) and logistic/inverse-logistic bases'],
 ['Additive cubic splines','Knot locations fitted in training folds'],
 ['Yeo–Johnson','Fold-fitted power transformation'],
 ['Relative power / CLR','Relative power and centered-log-ratio balances; degenerate single-band CLR omitted'],
 ['Composite EEG blocks','Ratios, normalized spectral entropy, moments, peak frequencies and sample entropy']
]
table(['Family','Included transform / feature construction'],family_rows,[2.2,5.1],7.8)
para('Different outer folds selected different model families: gamma polynomial degree 2; composite linear; theta sigmoid; alpha exponential/inverse exponential; and theta+beta+gamma sigmoid. This selection instability is consistent with the near-zero overall association and suggests no stable universal band formula in this feature table.')

# ----- NEMAR analysis -----
doc.add_heading('7. Independent non-laser EEG cohort: NEMAR nm001197', level=1)
para('NEMAR nm001197 is a non-laser high-frequency stimulation / secondary-hyperalgesia EEG dataset. Its public record describes 16 healthy adults and 32 BDF recordings (two per person): eyes-closed resting EEG before HFS and after HFS, with 64 scalp EEG channels sampled at 2,048 Hz. A public participant table contains HFS pain NRS, pinprick pain NRS, stimulation current and pre/post temporal-order-judgement PSS measures. These scores are participant/condition-level, not trial-wise pain labels matched to extracted EEG windows.')
summary_nemar=[
 ['HFS pain NRS','16','7.625','1.544','7','5–10'],
 ['Pinprick pain NRS','16','3.250','1.238','3','2–5'],
 ['HFS electrical intensity','16','13.625','5.691','12','5–30 mA'],
 ['PSS before HFS','16','−14.968','13.124','−15.380','−41.227 to 8.067 ms'],
 ['PSS after HFS','16','−30.298','18.191','−36.110','−51.386 to 18.277 ms'],
 ['PSS shift (post − pre)','16','−15.330','22.611','−15.652','−47.340 to 36.235 ms']
]
table(['Measure','n','Mean','SD','Median','Range'],summary_nemar,[2.15,.45,.8,.8,.8,2.25],7.5)
add_picture(os.path.join(ASSET,'nemar_pain_ratings.png'),4.8,'Figure 3. HFS and pinprick ratings are correlated across participants; this is not an EEG-feature prediction result.')

doc.add_heading('7.1 Paired condition contrasts', level=2)
paired=[
 ['HFS NRS − pinprick NRS','Paired t-test','21.706','15','9.61 × 10⁻¹³','4.375','3.945 to 4.805','All 16 participants had a higher HFS rating.'],
 ['HFS NRS − pinprick NRS','Exact Wilcoxon','W=0','—','3.05 × 10⁻⁵','4.375','3.945 to 4.805','Same directional result.'],
 ['PSS post − pre','Paired t-test','−2.712','15','0.0161','−15.330','−27.378 to −3.282','13/16 participants had a lower PSS after HFS.'],
 ['PSS post − pre','Exact Wilcoxon','W=22','—','0.0155','−15.330','−27.378 to −3.282','PSS is a sensory temporal-order measure, not a pain scale.']
]
table(['Contrast','Test','Statistic','df','p','Mean difference','95% CI','Interpretation'],paired,[1.4,1.15,.7,.35,.8,.8,1.1,1.5],6.8)
doc.add_heading('7.2 Correlations', level=2)
corr=[
 ['HFS current (mA) vs HFS NRS','−0.252','0.346','−0.004','0.988','Not significant'],
 ['HFS current (mA) vs pinprick NRS','−0.118','0.663','0.014','0.959','Not significant'],
 ['HFS NRS vs pinprick NRS','0.854','2.51×10⁻⁵','0.871','1.12×10⁻⁵','Strong positive cross-participant association; Holm-adjusted Pearson p=0.000125'],
 ['HFS NRS vs PSS shift','−0.344','0.192','−0.297','0.264','Not significant'],
 ['Pinprick NRS vs PSS shift','−0.327','0.217','−0.335','0.205','Not significant']
]
table(['Variable pair','Pearson r','Pearson p','Spearman rho','Spearman p','Interpretation'],corr,[2.05,.72,.95,.85,.95,2.2],7.0)
para('The stimulation current did not correlate significantly with either reported pain rating in this small sample. This reinforces that a physical dose or current should not be substituted for subjective pain. HFS and pinprick NRS scores were strongly correlated across people, which may reflect shared participant-level pain sensitivity, but this association is between reported outcomes—not between EEG features and pain.')
para('PSS decreased on average after HFS, with a statistically significant paired contrast, but PSS measures tactile temporal-order judgement and must not be interpreted as pain intensity. No raw BDF EEG signal features, band powers, event-related potentials or connectivity values were computed in this analysis.')

# ----- formula catalogue -----
doc.add_heading('8. Formula catalogue F00–F39 and actual application status', level=1)
para('The project formula registry includes 40 IDs. It is a catalogue of score estimators, statistical association methods, calibration tools, event-locked ERP candidates and engineered EEG feature families. It is not the same object as the separate 342 candidate Ridge formula search. Only models with a real, correctly aligned EEG feature matrix and target can be scored; catalogue membership does not imply that a formula was run on every data source.')
with open('/mnt/data/source_materials/formula_catalog.json',encoding='utf-8') as f: catalog=json.load(f)
formula_table=[]
for item in catalog:
    fid=item.get('formula_id','')
    name=item.get('display_name','')
    family=item.get('family','')
    role=item.get('role','')
    status=item.get('status','')
    note=item.get('note','')
    # Evidence-aware status summary, shortened to keep the full catalogue legible.
    if fid=='F00': ev='Applied as the reference mean baseline.'
    elif fid=='F02': ev='Ridge-family Gozzi benchmark; exact ID refit not asserted.'
    elif fid=='F06': ev='Spline-Ridge family benchmark; exact ID refit not asserted.'
    elif fid=='F05': ev='Polynomial family in 342 search; no standalone ID metric.'
    elif fid in ['F01','F03','F04','F07','F08','F09','F10','F11','F12','F13','F14','F15']:
        ev='No standalone ID-specific held-out metric.'
    elif fid in ['F16','F17']: ev='EEG-feature association not computed.'
    elif fid=='F18': ev='Requires >=4 calibration labels/person + future holdout.'
    elif fid=='F19': ev='Requires ordered repeated predictions; not run.'
    elif fid in ['F20','F21','F22','F23','F24','F25','F26','F27']:
        ev='Requires event-locked EEG features and matched trial NRS.'
    elif fid in ['F28','F29','F30']: ev='Reference/demo only; not individual-score validated.'
    elif fid in ['F31','F32','F33','F34','F35','F36','F37','F38']:
        ev='Predictor feature only; requires a separate fitted score model.'
    elif fid=='F39': ev='Neonatal placeholder; not operationalized.'
    else: ev='Not reported.'
    role_display={
      'pain_score_model':'Pain score','statistical_association':'Association statistic',
      'personal_calibration_utility':'Calibration utility','temporal_postprocessing':'Temporal utility',
      'event_locked_pain_score_model':'ERP score model','reference_only_not_deployable':'Reference only',
      'predictor_feature_family':'Predictor feature','not_implemented_population_specific_placeholder':'Placeholder'
    }.get(role,role)
    formula_table.append([fid,name,family,role_display,status,ev])
table(['ID','Formula / feature','Family','Role','Code status','Non-laser evidence status'],formula_table,[.45,2.0,1.15,1.1,.95,1.85],6.7)
para('F00–F15 are the principal score model bank. F16–F17 are association statistics rather than standalone scores. F18–F19 are calibration/temporal utilities requiring a specific deployment design. F20–F27 require event-locked N1/N2/P2/AEP features. F28–F30 are reference or aggregate demonstrations only. F31–F38 are predictor-feature families, not pain-score equations. F39 is a neonatal placeholder. The available data do not justify claiming that every one of these IDs has been empirically evaluated on non-laser signals.')

# ----- Dataset inventory -----
page()
doc.add_heading('9. Non-laser dataset coverage register', level=1)
para('The register below preserves all 22 sources from the existing non-laser inventory, including sources that do not contain EEG. “Include” means that the source can support a modality-specific or future validation track; it does not mean that the EEG formulas were fit. Sources without EEG remain useful behavioral or sensor comparators but cannot be used for EEG-only formula evaluation.')
register=[
 ['Gozzi 2024 feature table','NRS 0–10, event-level','EEG summary features','Actual held-out models fitted; primary result'],
 ['NEMAR on008349 / ds008349','Thermal/chemical behavioral measures; verify numeric scale/timing','63-ch EEG + GSR/ECG subset','Metadata verified; 114 GB raw data not processed'],
 ['NEMAR nm001197','HFS and pinprick NRS; participant/condition level','64-ch EEG; 2 resting recordings/person','Participant ratings analysed; EEG features not extracted'],
 ['NEMAR nm000349 migraine','Clinical migraine phenotype; concurrent pain intensity unconfirmed','Ultra-high-density EEG','Disease EEG; pain-intensity target not established'],
 ['QST 125 (y6v3rtpgps v2)','Mechanical/thermal/electrical pain thresholds','No EEG','Participant-level thresholds; no trial-level data'],
 ['QST 127 (9v8ndhctvz v3)','Thresholds and selected VAS outcomes; modality-specific','No EEG','Non-laser endpoints only; laser variables kept separate'],
 ['PhysioPain (mf2cgph9cy v4)','McGill pain questionnaire','Single-channel MindWave EEG + E4','Signal/survey temporal pairing not confirmed'],
 ['Neonatal heel-lance','PIPP procedural score','20-ch EEG','Safeguarded access; distinct neonatal scale'],
 ['tDCS pain-threshold EEG','Heat/pressure thresholds and ratings; session-level','Resting/TMS-evoked EEG','Not a continuous trial NRS matrix'],
 ['PainMonit Clinical / PMCD','Repeated timestamped NRS 0–10','Peripheral physiology; no EEG','Useful non-EEG time-series comparator'],
 ['PainMonit Experimental / PMED','Continuous CoVAS + thermode temperature','Peripheral physiology; no EEG','Useful synchronized non-EEG comparator'],
 ['Trigeminal neuralgia ds005713','BPI-facial recall-period score','MRI/fMRI; no EEG','Clinical outcome context only'],
 ['Osteoarthritis Initiative','WOMAC/KOOS visit-level pain','Imaging/clinical; no EEG','Longitudinal clinical pain context'],
 ['MIMIC-IV-ED','Triage/time-stamped clinical pain fields','Vitals/EHR; no EEG','Acute clinical context; credentialed data'],
 ['Sickle-cell EHR cohort','Repeated patient-reported NRS','EHR/vitals; no EEG','Longitudinal clinical pain context'],
 ['UNBC-McMaster shoulder archive','Facial PSPI/frame labels','Video; no EEG','Behavioral computer-vision comparator'],
 ['EmoPain','Protective behavior/annotations; numeric NRS not established','IMU/EMG; no EEG','Movement behavior comparator'],
 ['Paingen ds004746','Trial-level LMS pain intensity/unpleasantness','fMRI; no EEG','Non-laser brain-imaging comparator'],
 ['BioVid heat pain','Five calibrated pain classes','Video/GSR/ECG/EMG; no EEG','Class-level physiology comparator, not NRS regression'],
 ['Q-Pain QA','Textual pain-management QA','Text only; no EEG','Not a physiological intensity dataset'],
 ['Brain connectivity/placebo ds000208','Clinical cohort-specific outcomes','MRI/fMRI; no EEG','Clinical brain-imaging comparator'],
 ['Earlier QST 125 release','Participant-level QST thresholds','No EEG','Older/duplicate version; avoid double-counting cohort']
]
table(['Dataset','Pain label / outcome','Signals','Analysis status / boundary'],register,[1.65,2.0,1.55,2.15],6.75)

# ----- Interpretation and next steps -----
page()
doc.add_heading('10. Conclusions and next-stage analysis priorities', level=1)
callout('What the current evidence supports', 'The 0–10 EEG pain-intensity score is not yet validated. The only fitted non-laser EEG feature table produces weak out-of-sample association and compressed predictions. The larger 342-formula search yields no reliable improvement over the mean baseline. The second EEG cohort confirms pain-rating structure at participant level but cannot test EEG formula performance until raw EEG is aligned with its labels.', GOLD)
for x in [
 'First, extract and inspect NEMAR nm001197 raw BDF signals, but respect its pre/post condition label granularity: do not duplicate one HFS or pinprick rating across arbitrary 2-second windows. The correct unit is participant-condition unless genuine event-level pain labels are found.',
 'Second, audit NEMAR on008349 participants.tsv, task events and questionnaire/behavioral files to confirm an observed numeric pain rating and its timing. Only then select the appropriate tasks and compute EEG features.',
 'Third, retrieve PhysioPain signal and survey files and verify participant/session/survey timing before using MPQ as a label. Treat single-channel MindWave features as a separate EEG domain.',
 'Fourth, preserve neonatal heel-lance as a dedicated PIPP modelling track; do not convert PIPP to NRS or merge neonatal and adult score distributions.',
 'Fifth, use the 125-person QST set for sensory-threshold and sensitization association analysis, not for EEG formula fitting. Thresholds are stimulus levels at pain onset, and trial-level responses are not included in the public release.',
 'Sixth, apply all candidate models with participant-grouped nested validation, training-fold-only transformations and cluster bootstrap. Compare EEG-only models with mean and appropriate modality-specific controls, but never put stimulus intensity into an EEG-only score.',
 'Seventh, decompose within-person and between-person associations. Test chronological holdout, calibration slope/intercept, ordinal agreement, within-one-point accuracy, subject-level Spearman trends and cross-cohort transfer.',
 'Finally, freeze one small set of scientifically motivated model families before external validation. Do not select the best model from hundreds of equations on the same held-out data and then describe its minimum error as independent validation.'
]: bullet(x)
para('Recommended modelling direction: a separately calibrated within-person score and/or ordinal/distributional mixed-effects model, with a nonlinear location-scale component for the observed U-shaped residual variance. This is a research direction, not an established solution. A variance correction alone cannot fix the severe score compression seen in the current models.')

# ----- Limitations and references -----
doc.add_heading('11. Limitations and evidence boundary', level=1)
for x in [
 'The current local Gozzi run uses precomputed EEG summary features, not raw waveform reprocessing. Exact channel, reference, filtering, band edges and time windows are not harmonized across datasets.',
 'The old 342-formula run and later Gozzi held-out model run use different data handling and splits. Results are reported separately.',
 'The 16-person nm001197 analysis is participant-level and small. Correlations and paired tests do not establish EEG biomarkers or generalizability.',
 'Several registry datasets have pain thresholds, retrospective questionnaires, composite neonatal scores, binary classes or fMRI rather than trial-level adult NRS and EEG. Their outcomes must remain distinct.',
 'No raw EEG binaries from nm001197, on008349, PhysioPain or neonatal data were successfully loaded in this runtime; the feature-extraction and formula-fitting steps remain not run for those sources.',
 'The NEMAR and Mendeley source metadata describe designs and files, not independent re-analysis of all raw observations. Trial counts in design descriptions are not assumed to be usable post-QC counts.'
]: bullet(x)

page()
doc.add_heading('12. Sources and reproducibility links', level=1)
refs=[
 'Gozzi et al. 2024. Unravelling the physiological and psychosocial signatures of pain by machine learning. Dataset: https://zenodo.org/records/12570277. DOI: https://doi.org/10.1016/j.medj.2024.07.016.',
 'Gozzi project model code: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Hrishi/pain-regression/model.py. Held-out predictions: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Hrishi/pain-regression/external_predictions.csv.gz.',
 '342-formula report: https://github.com/AmDeep/EEG-Analysis-Review/blob/main/Amar/Formulaic_Tests/NonLinearTests/EEG_Nonlinear_Formula_Expansion_and_Validation.md.',
 'Osumi M. 2026. High-frequency stimulation–induced secondary hyperalgesia: Data in healthy adults. NEMAR nm001197. https://nemar.org/dataset/nm001197. DOI: https://doi.org/10.82901/nemar.nm001197. Figshare source DOI: https://doi.org/10.6084/m9.figshare.33318534.v1.',
 'Champagne A, Coll MP, Coll LAB. 2026. A comprehensive physiological dataset of pain and aversive modalities for pain biomarkers research. NEMAR on008349. https://nemar.org/dataset/on008349. DOI: https://doi.org/10.82901/nemar.on008349.',
 'Lötsch J, Flühr K, Neddermeyer TJ. 2026. Quantitative sensory testing dataset with capsaicin and menthol sensitization, 125 healthy volunteers. Mendeley Data v2. https://data.mendeley.com/datasets/y6v3rtpgps/2. DOI: https://doi.org/10.17632/y6v3rtpgps.2.',
 'PhysioPain / Multimodal Pain Dataset. Mendeley Data v4. https://data.mendeley.com/datasets/mf2cgph9cy/4. DOI: https://doi.org/10.17632/mf2cgph9cy.4.',
 'Neonatal heel-lance dataset. UK Data Service ReShare. https://reshare.ukdataservice.ac.uk/853311/. DOI: https://doi.org/10.5255/UKDA-SN-853311.',
 'PainMonit Dataset. Figshare. https://doi.org/10.6084/m9.figshare.26965159.',
 'Open data inventory and complete formula catalogue are included in the companion workbook. Dataset-level links and access notes appear in the Dataset_Register and Sources worksheets.'
]
for i,rtext in enumerate(refs,1):
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.18); p.paragraph_format.first_line_indent=Inches(-.18); p.paragraph_format.space_after=Pt(3)
    run=p.add_run(f'{i}. {rtext}'); run.font.size=Pt(8)

# Metadata and save
props=doc.core_properties
props.title='Non-Laser Pain-Intensity Dataset and EEG Formula Validation'
props.subject='Statistical analysis of non-laser pain signals, score trends, and EEG formula validation'
props.author='OpenAI'
props.keywords='EEG, pain intensity, NRS, non-laser, formula validation, statistical analysis'
doc.save(OUT)
print(OUT)
