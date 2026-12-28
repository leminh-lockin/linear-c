# Who has measured characters per visual token on frozen VLMs? (Muse, checked by the lead, 2026-12-28)

**Checked in the full text by the lead:**
- **FICO** (Findings of ACL 2026, paper 1758, https://aclanthology.org/2026.findings-acl.1758/): ordinary Qwen3-VL-2B, pages of about 1,600 text tokens per image. CER 33.88% at 1.84 text tokens per visual token, 25.06% at 0.46, 76.98% at 4.36. Same model as ours, far longer pages. So our low error holds for **short** pages only, until shown otherwise.
- 2611.01517 VLMs Read Aloud: Qwen3-VL-2B recognises 62% of answers at 15 px characters.
- 2602.02539: DejaVuSans on DeepSeek-OCR, InternVL3.5, Qwen2.5-VL; stable below 5,000 characters per page, collapse above 15,000; no 5% point.

**Missed by Muse, found by the lead while checking:** FocusVTC (2609.36651) compares 15 fonts on frozen Qwen3.5-9B with random text and defines a 5% CER threshold; DejaVu Sans and Verdana pass it first, at 9 pt and 72 DPI. **The nearest published font search.**

**From Muse, not checked:** "A Picture is Worth a Thousand Tokens" (ICML 2026 listing): Qwen3-VL-235B, 0.8% CER at 6 pt.

**Consequence for our claims:** that small ordinary letters save tokens is known. New would be only this model's curve on short pages, and what learned shapes add to it. Page length is a confound to name in the report.
