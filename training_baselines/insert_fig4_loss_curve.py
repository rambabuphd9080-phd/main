import copy
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

DOCX_PATH = r"C:\Users\kalya\parkinson_Q1\paper\Q1_paper.docx"
IMG_PATH = r"C:\Users\kalya\parkinson_Q1\_dl\vklnet_fold0_loss_curve.png"

doc = Document(DOCX_PATH)

# Locate the Fig. 3 caption paragraph (bold+italic "Fig. 3. " run + description run)
fig3_cap_p = None
for p in doc.paragraphs:
    if p.text.startswith("Fig. 3. "):
        fig3_cap_p = p
        break
assert fig3_cap_p is not None, "Fig. 3 caption paragraph not found"

# 1) New paragraph for the image, centered -- matches Fig.1/2/3 image-paragraph style
img_p_elm = copy.deepcopy(fig3_cap_p._p)
# clear its runs, keep nothing from fig3 text
for child in list(img_p_elm):
    if child.tag == qn('w:r'):
        img_p_elm.remove(child)
fig3_cap_p._p.addnext(img_p_elm)
from docx.text.paragraph import Paragraph
img_p = Paragraph(img_p_elm, fig3_cap_p._parent)
img_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
img_run = img_p.add_run()
img_run.add_picture(IMG_PATH, width=Inches(5.8))

# 2) New caption paragraph after the image paragraph, same structure as Fig.3's caption:
#    bold+italic "Fig. 4. " run, then plain description run
cap_p_elm = copy.deepcopy(fig3_cap_p._p)
for child in list(cap_p_elm):
    if child.tag == qn('w:r'):
        cap_p_elm.remove(child)
img_p._p.addnext(cap_p_elm)
cap_p = Paragraph(cap_p_elm, fig3_cap_p._parent)

r1 = cap_p.add_run("Fig. 4. ")
r1.bold = True
r1.italic = True
r2 = cap_p.add_run(
    "Training and validation loss curves for VKLNet (fold 0 of the real GroupKFold(5) "
    "split, 50 epochs; vklnet_fold0_loss_curve.png, vklnet_fold0_epoch_log_run.py), showing "
    "the combined binary-cross-entropy and physics-regularized training objective "
    "decreasing steadily while validation loss reaches its minimum around epoch 19 "
    "(peak val AUC 0.9081, final-epoch val AUC 0.8734) before mild overfitting "
    "in later epochs, consistent with the fold's reported final AUC of 0.8736 in Table 2."
)

doc.save(DOCX_PATH)
print("Saved.")
