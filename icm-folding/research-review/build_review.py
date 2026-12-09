"""Build the scoped experiment review with the bundled python-docx runtime."""
import hashlib
import json
import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
COMMIT='347aa25'
BASE=f'https://github.com/c-tustin/JEPA-Identifiability-Predictive-Subspaces/blob/{COMMIT}/'
SOURCE_DEFINITIONS={
'S1':('Shared-batch objectives and local coefficient-1 tests','icm-folding/mlp-gradient-study/output/RESULTS.md','Empirical; all baseline and local-gradient rows.'),
'S2':('Local-gradient strength control','icm-folding/mlp-gradient-study/output/STRENGTH.md','Empirical; baseline, Local 1 and Local 100 only; global row excluded.'),
'S3':('Five newly collected follow-up sources','icm-folding/mlp-gradient-study/output/FRESH.md','Empirical; four objective rows only; global-mining row excluded.'),
'S4':('Raw observation / own-code InfoNCE results','icm-folding/raw-embedding-infonce/output/RESULTS.md','Empirical; own-code method and its shared-batch objective comparators.'),
'S4a':('Own-code InfoNCE convergence and scorer diagnostics','icm-folding/raw-embedding-infonce/output/convergence/RESULTS.md','Deterministic replay and diagnostic; not an additional source cohort.'),
'S5':('Scalar projected-area InfoNCE results','icm-folding/scalar-area-infonce/output/RESULTS.md','Empirical; single loss, scalar observations.'),
'S6':('Area-only three-objective comparison','icm-folding/scalar-area-comparison/output/RESULTS.md','Empirical; 45 fits, including 15 exact InfoNCE replays.'),
'S7':('Three one-at-a-time area-only SIGReg interventions','icm-folding/scalar-area-comparison/output/ablations/RESULTS.md','Empirical; 60 fits, including 15 exact baseline replays.'),
'S8':('Shared-input multimodal OU results','icm-folding/shared-occupancy-ou/output/RESULTS.md','Empirical; whole paired trajectory input shared by both losses.'),
'S9':('ICM-marginal-matched OU results','icm-folding/icm-matched-ou/output/RESULTS.md','Empirical; all three arms have shared observation tensors.'),
'S10':('Shared stay-pair allocation experiment','icm-folding/occupancy-causal-dwell/output/RESULTS.md','Empirical; identical observations in both losses, including stays.'),
'S11':('Conditional monotonicity proof and scope','icm-folding/no-fold-proof/README.md','Analytic material only; empirical fits excluded.'),
'S12':('Fold-development mathematical framework','icm-folding/fold-development/README.md','Analytic definitions and sufficient conditions only; empirical examples excluded.'),
'S13':('Unfinished observation-only move-metric weighting protocol','icm-folding/label-free-fix/PROTOCOL.md','Local protocol only. No completed outcome tables found; not empirical success.')}
EXTERNAL={
'E1':('Balestriero and LeCun, LeJEPA (2025)','https://arxiv.org/abs/2511.08544'),
'E2':('Assran et al., I-JEPA (2023)','https://arxiv.org/abs/2301.08243'),
'E3':('Zimmermann et al., Contrastive Learning Inverts the Data Generating Process (2021)','https://proceedings.mlr.press/v139/zimmermann21a.html'),
'E4':('Behrmann et al., Invertible Residual Networks (2019)','https://proceedings.mlr.press/v97/behrmann19a.html')}
EXCLUDED=[
('icm-folding/ema-study/PROTOCOL.md','Separate regularizer endpoint minibatches, including the underlying models used for averaging.'),
('icm-folding/weighted-moments-validation/PROTOCOL.md','Alignment and SIGReg use independently indexed minibatches.'),
('icm-folding/inverse-occupancy-lr/README.md','Legacy regularizer-input plans are separate from alignment.'),
('explanations/occupancy-folding/README.md','Legacy native separate-minibatch training and changed SIGReg-only occupancy arms.'),
('explanations/occupancy-folding/gradient-followup/PROTOCOL.md','Separate regularizer batches and additional order-probe exposure; empirical repair results excluded.'),
('explanations/occupancy-folding/matched-concentration/PROTOCOL.md','Regularizer-only distribution intervention with alignment held on other observations.'),
('explanations/occupancy-folding/hypothesis-guarantee/PROTOCOL.md','Empirical spline and concentration fits fail exact-observation criterion; mathematical construction retained separately.'),
('icm-folding/initialization-crossing/PROTOCOL.md','Independent alignment and regularizer index streams.'),
('icm-folding/sampling-crossing/PROTOCOL.md','Independent alignment and regularizer index streams.'),
('icm-folding/loss-source-crossing/PROTOCOL.md','Different loss sources and/or separate loss index streams.'),
('icm-folding/occupancy-integral/BIRTH_PROTOCOL.md','Optimizer forks of historical fits with separate loss minibatches.'),
('icm-folding/occupancy-feature-isolation/PROTOCOL.md','Separate regularizer-measure and native-alignment observations; its descendant empirical mechanism sweeps are not used.'),
('icm-folding/multidim-sigreg/PROTOCOL.md','Separate alignment and regularizer index streams; no dimensional outcome counts retained.'),
('icm-folding/multistate-sigreg/PROTOCOL.md','Separate alignment and regularizer index streams; no dimensional outcome counts retained.'),
('icm-folding/fold-downstream/PROTOCOL.md','Evaluates encoders trained in the excluded separate-batch crossing; no outcome counts used.'),
('icm-folding/mlp-gradient-study/output/MINING.md','Global auxiliary mining introduces additional encoder observation exposure not consumed by SIGReg; conservatively excluded.')]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def font(run,size=None,bold=False):
    run.font.name='Times New Roman'
    for key in ('ascii','hAnsi','eastAsia','cs'):run._element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:'+key),'Times New Roman')
    if size:run.font.size=Pt(size)
    if bold:run.bold=True


def link(p,text,url,size=None):
    if not url:
        r=p.add_run(text);font(r,size);return
    rid=p.part.relate_to(url,RT.HYPERLINK,is_external=True)
    h=OxmlElement('w:hyperlink');h.set(qn('r:id'),rid)
    r=OxmlElement('w:r');pr=OxmlElement('w:rPr')
    fonts=OxmlElement('w:rFonts')
    for key in ('ascii','hAnsi','eastAsia','cs'):fonts.set(qn('w:'+key),'Times New Roman')
    pr.append(fonts)
    color=OxmlElement('w:color');color.set(qn('w:val'),'1F4E79');pr.append(color)
    if size:
        z=OxmlElement('w:sz');z.set(qn('w:val'),str(int(size*2)));pr.append(z)
    r.append(pr);t=OxmlElement('w:t');t.text=text;r.append(t);h.append(r);p._p.append(h)


def reference(key):
    if key in EXTERNAL:return EXTERNAL[key]
    title,path,_=SOURCE_DEFINITIONS[key]
    return title, None if key=='S13' else BASE+path


def rich(p,text,size=None):
    parts=re.split(r'(\[\[(?:S\d+[a-z]?|E\d+)\]\])',text)
    for part in parts:
        if part.startswith('[[') and part.endswith(']]'):
            key=part[2:-2];_,url=reference(key);link(p,f'[{key}]',url,size)
        elif part:
            r=p.add_run(part);font(r,size)


def table(doc,spec):
    t=doc.add_table(rows=1,cols=len(spec['headers']));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for column,width in zip(t.columns,spec['widths']):column.width=Inches(width)
    for cell,width in zip(t.rows[0].cells,spec['widths']):cell.width=Inches(width)
    for idx,rowdata in enumerate([spec['headers']]+spec['rows']):
        row=t.rows[0] if idx==0 else t.add_row()
        trpr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trpr.append(cant)
        if idx==0:
            repeat=OxmlElement('w:tblHeader');repeat.set(qn('w:val'),'true');trpr.append(repeat)
        for j,(cell,text,width) in enumerate(zip(row.cells,rowdata,spec['widths'])):
            cell.width=Inches(width);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
            tcpr=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
            for edge in ('top','left','bottom','right'):
                el=OxmlElement('w:'+edge);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D9D9D9');borders.append(el)
            tcpr.append(borders)
            mar=OxmlElement('w:tcMar')
            for edge in ('top','bottom','left','right'):
                el=OxmlElement('w:'+edge);el.set(qn('w:w'),'65');el.set(qn('w:type'),'dxa');mar.append(el)
            tcpr.append(mar)
            if idx==0:
                shd=OxmlElement('w:shd');shd.set(qn('w:fill'),'E7E6E6');tcpr.append(shd)
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.0
            if idx==0:p.paragraph_format.keep_with_next=True
            rich(p,text,10.5)
            if idx==0:
                for r in p.runs:r.bold=True
    doc.add_paragraph().paragraph_format.space_after=Pt(0)


def main():
    data=json.loads((HERE/'review-content.json').read_text())
    doc=Document();section=doc.sections[0]
    section.page_width=Inches(8.5);section.page_height=Inches(11)
    section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Inches(1)
    section.header_distance=section.footer_distance=Inches(.45)
    for name in ('Normal','Title','Heading 1','Heading 2','List Bullet','Caption','Header','Footer'):
        st=doc.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
        st.font.size=Pt(12)
        rp=st.element.get_or_add_rPr();fonts=rp.get_or_add_rFonts()
        for k in ('ascii','hAnsi','eastAsia','cs'):fonts.set(qn('w:'+k),'Times New Roman')
        for k in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):fonts.attrib.pop(qn('w:'+k),None)
    normal=doc.styles['Normal'].paragraph_format;normal.line_spacing=1.1;normal.space_after=Pt(6);normal.widow_control=True
    for name,size in [('Title',18),('Heading 1',15),('Heading 2',12)]:
        st=doc.styles[name];st.font.size=Pt(size);st.font.bold=True
        st.paragraph_format.keep_with_next=True;st.paragraph_format.space_before=Pt(12 if name!='Title' else 0);st.paragraph_format.space_after=Pt(6)
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')
    h=section.header.paragraphs[0];rich(h,'ICM folding research review',9)
    f=section.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=f.add_run();font(r,9);field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');f._p.append(field)
    for page_index,page in enumerate(data['pages']):
        if page_index==0:
            doc.add_paragraph(data['title'],'Title')
            p=doc.add_paragraph();rich(p,'Evidence review prepared '+data['date'],10)
        heading=doc.add_paragraph(page['heading'],'Heading 1')
        if page_index:heading.paragraph_format.page_break_before=True
        for block in page['blocks']:
            if 'p' in block:rich(doc.add_paragraph(),block['p'])
            elif 'small' in block:
                p=doc.add_paragraph();rich(p,block['small'],10)
            elif 'h2' in block:doc.add_paragraph(block['h2'],'Heading 2')
            elif 'bullets' in block:
                for item in block['bullets']:rich(doc.add_paragraph(style='List Bullet'),item)
            elif 'table' in block:table(doc,block['table'])
            elif 'refs' in block:
                for key in block['refs']:
                    title,url=reference(key);p=doc.add_paragraph();p.paragraph_format.space_after=Pt(5)
                    rich(p,f'{key}. ',10);link(p,title,url,10)
                    if key=='S13':rich(p,' — local protocol: icm-folding/label-free-fix/PROTOCOL.md; no completed outcomes.',10)
    doc.core_properties.title=data['title'];doc.core_properties.subject='Strict exact-observation experiment review'
    doc.core_properties.author='';doc.core_properties.keywords='ICM, SIGReg, InfoNCE, VICReg, folding, scope-filtered review'
    output=HERE/'folding-experiments-review.docx';doc.save(output)
    included=[]
    for key,(title,path,note) in SOURCE_DEFINITIONS.items():
        p=ROOT/path;assert p.exists(),p
        included.append(dict(id=key,title=title,path=path,sha256=sha(p),scope=note))
    excluded=[]
    for path,reason in EXCLUDED:
        p=ROOT/path
        excluded.append(dict(path=path,sha256=sha(p) if p.exists() else None,reason=reason))
    code_sources=[
        'icm-folding/mlp-gradient-study/run.py','icm-folding/raw-embedding-infonce/run.py',
        'icm-folding/scalar-area-infonce/run.py','icm-folding/scalar-area-comparison/run.py',
        'icm-folding/scalar-area-comparison/ablations.py','icm-folding/shared-occupancy-ou/run.py',
        'icm-folding/icm-matched-ou/run.py','icm-folding/occupancy-causal-dwell/run.py']
    audit=dict(date='2026-12-08',scope=data['scope'],retained_sources=included,excluded_empirical_families=excluded,
        code_audit=[dict(path=p,sha256=sha(ROOT/p)) for p in code_sources],external_sources=EXTERNAL,
        docx_sha256=sha(output),builder_sha256=sha(Path(__file__)),content_sha256=sha(HERE/'review-content.json'),
        authoring_runtime='Bundled python-docx via load_workspace_dependencies; rendering required before delivery.',
        training_rerun=False)
    (HERE/'source-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    text=json.dumps(data,ensure_ascii=False)
    print(json.dumps(dict(output=str(output),planned_pages=len(data['pages']),approx_words=len(text.split()),
                         docx_bytes=output.stat().st_size,retained_sources=len(included),excluded_families=len(excluded)),indent=2))


if __name__=='__main__':main()
