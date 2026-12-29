**{{verdict}}.** Không bộ chữ hay ký hiệu học được nào xuống tới 5% lỗi trên test: tốt nhất là {{C.cer('clean','S256_s1')}}, và không bộ nào hơn chữ in thường một cách chắc chắn. **Chạy model ở 4-bit thì mã học được mất luôn lợi thế nhỏ còn lại**: ba trong bốn bộ kém chữ thường rõ rệt, ví dụ S256 seed 0 sai {{FB.cer('fourbit','S256_s0')}} so với {{FB.cer('fourbit','H')}}; chữ thường gần như không đổi về trung bình. Bỏ hướng tiết kiệm token bằng chữ học được với model này.

# Báo cáo Run 002: chữ cái hay ký hiệu? (28/12/2026)

**Câu hỏi.** Cùng 64 visual token, cách nào đưa tiếng Anh vào Qwen3-VL-2B đóng băng tốt nhất: chữ in thường cỡ nhỏ (H), chữ cái học được (L), hay 256 ký hiệu học được, mỗi ký hiệu một đến bốn chữ (S256)?

## 1. Kết quả test

{{C.pages('clean','H')}} trang test (abstract arXiv tháng 12/2026), đọc một lần. CER là tỉ lệ lỗi ký tự, kèm khoảng 95%. Gain là số token nếu gửi bằng text, chia cho 64. "Trang hỏng" là trang sai trên 50%. Nguồn: `{{C.name}}`.

| Nhánh | CER | Trung vị | Trang hỏng | Gain | Ký tự / visual token |
|---|---|---|---|---|---|
| **H**: Lato, chưa học gì | **{{C.ci('clean','H')}}** | {{C.median('clean','H')}} | {{C.lost('clean','H')}} | {{round(gain('H'),2)}} | {{round(density('H'),1)}} |
| **L**: chữ học được, seed 0 | {{C.ci('clean','L_s0')}} | {{C.median('clean','L_s0')}} | {{C.lost('clean','L_s0')}} | {{round(gain('L_s0'),2)}} | {{round(density('L_s0'),1)}} |
| L, seed 1 | {{C.ci('clean','L_s1')}} | {{C.median('clean','L_s1')}} | {{C.lost('clean','L_s1')}} | {{round(gain('L_s1'),2)}} | {{round(density('L_s1'),1)}} |
| **S256**: ký hiệu, seed 0 | {{C.ci('clean','S256_s0')}} | {{C.median('clean','S256_s0')}} | {{C.lost('clean','S256_s0')}} | {{round(gain('S256_s0'),2)}} | {{round(density('S256_s0'),1)}} |
| S256, seed 1 | {{C.ci('clean','S256_s1')}} | {{C.median('clean','S256_s1')}} | {{C.lost('clean','S256_s1')}} | {{round(gain('S256_s1'),2)}} | {{round(density('S256_s1'),1)}} |
| H512: chữ in, đoạn dài hơn | {{C.ci('clean','H512')}} | {{C.median('clean','H512')}} | {{C.lost('clean','H512')}} | {{round(gain('H512'),2)}} | {{round(density('H512'),1)}} |
| Trang trắng / trang của đoạn khác | {{C.cer('clean','blank')}} / {{C.cer('clean','other')}} | | | | |

Chênh lệch theo cặp trang (điểm phần trăm, âm là nhánh đầu tốt hơn): L − H: {{C.diff('clean','L_s0','H')}} và {{C.diff('clean','L_s1','H')}}. S256 − H: {{C.diff('clean','S256_s0','H')}} và {{C.diff('clean','S256_s1','H')}}. S256 − L: {{C.diff('clean','S256_s0','L_s0')}} và {{C.diff('clean','S256_s1','L_s1')}}.

**Đọc bảng này thế nào**

- **Học không giúp được gì đo được.** S256 trông thấp hơn H khoảng hai điểm, nhưng cả sáu khoảng tin cậy đều chứa 0.
- **Chữ thường tiết kiệm hơn.** H512 chứa đoạn dài hơn trong cùng 64 token (gain {{round(gain('H512'),2)}} so với {{round(gain('S256_s0'),2)}}) mà lỗi vẫn ngang ({{C.cer('clean','H512')}}), không cần huấn luyện.
- **Số trung bình do vài trang quyết định.** Trung vị chỉ 0 đến 2%; mỗi nhánh có 7 đến 9 trang mà model lặp mãi một cụm. Phân tích sau khi đã xem test: {{n_tex}} trang có công thức LaTeX sai {{with_tex('H')}} ở H và {{with_tex('S256_s1')}} ở S256 seed 1; các trang còn lại {{without_tex('H')}} và {{without_tex('S256_s1')}}. Phán quyết vẫn theo số trung bình, như đã chốt trước.
- **Validation đã quá lạc quan.** H chỉ sai 1,8% ở 60 trang dùng để chọn font, vì trong đó chỉ có 6 trang LaTeX.

![Cùng một đoạn ở H, L và S](run002_passage.png)

*Trang có CER trung vị của ba nhánh, không chọn bằng tay. Xanh là đúng, đỏ là sai.*

![40 ký hiệu dùng nhiều nhất, trước và sau khi học](run002_signs.png)

## 2. Thử thêm trên các bộ chữ đã học xong

| CER | H | L seed 0 / 1 | S256 seed 0 / 1 |
|---|---|---|---|
| Model 4-bit | {{FB.cer('fourbit','H')}} | {{FB.cer('fourbit','L_s0')}} / {{FB.cer('fourbit','L_s1')}} | {{FB.cer('fourbit','S256_s0')}} / {{FB.cer('fourbit','S256_s1')}} |
| *4-bit trừ bình thường, điểm* | {{quant('H')}} | {{quant('L_s0')}} / {{quant('L_s1')}} | {{quant('S256_s0')}} / {{quant('S256_s1')}} |
| JPEG 80 | {{RO.cer('jpeg80','H')}} | {{RO.cer('jpeg80','L_s0')}} / {{RO.cer('jpeg80','L_s1')}} | {{RO.cer('jpeg80','S256_s0')}} / {{RO.cer('jpeg80','S256_s1')}} |
| Thu nhỏ 5% rồi phóng lại | {{RO.cer('resize95','H')}} | {{RO.cer('resize95','L_s0')}} / {{RO.cer('resize95','L_s1')}} | {{RO.cer('resize95','S256_s0')}} / {{RO.cer('resize95','S256_s1')}} |
| Cùng từ, xáo thứ tự | {{OT.cer('words','H')}} | {{OT.cer('words','L_s0')}} | {{OT.cer('words','S256_s0')}} |
| Code Python | {{OT.cer('code','H')}} | {{OT.cer('code','L_s0')}} | {{OT.cer('code','S256_s0')}} |
| UUID | {{OT.cer('uuid','H')}} | {{OT.cer('uuid','L_s0')}} | {{OT.cer('uuid','S256_s0')}} |

| Chi phí một trang ({{len(BI.rows)//len(BI.arms)}} trang validation) | Token đầu vào | Token đầu ra | Encoder | Prefill | Tổng | CER |
|---|---|---|---|---|---|---|
| H | {{round(BI.mean('H','input_tokens'))}} | {{round(BI.mean('H','out_tokens'))}} | {{round(1000*BI.mean('H','encoder_s'))}} ms | {{round(1000*BI.mean('H','prefill_s'))}} ms | {{round(BI.mean('H','total_s'),2)}} s | {{pct(BI.mean('H','cer'))}} |
| L | {{round(BI.mean('L','input_tokens'))}} | {{round(BI.mean('L','out_tokens'))}} | {{round(1000*BI.mean('L','encoder_s'))}} ms | {{round(1000*BI.mean('L','prefill_s'))}} ms | {{round(BI.mean('L','total_s'),2)}} s | {{pct(BI.mean('L','cer'))}} |
| S256 | {{round(BI.mean('S256','input_tokens'))}} | {{round(BI.mean('S256','out_tokens'))}} | {{round(1000*BI.mean('S256','encoder_s'))}} ms | {{round(1000*BI.mean('S256','prefill_s'))}} ms | {{round(BI.mean('S256','total_s'),2)}} s | {{pct(BI.mean('S256','cer'))}} |
| Text | {{round(BI.mean('text','input_tokens'))}} | {{round(BI.mean('text','out_tokens'))}} | 0 ms | {{round(1000*BI.mean('text','prefill_s'))}} ms | {{round(BI.mean('text','total_s'),2)}} s | {{pct(BI.mean('text','cer'))}} |

## 3. Phase A trong năm dòng

1. **Token trắng, không phải phase.** Cùng pixel, thêm dải trắng: font thường từ {{PC.cer('A_grid_64','human')}} xuống {{PC.cer('B_grid_blank_85','human')}}; dời thêm 4 px không được gì ({{PC.cer('C_moved4_85','human')}}). Báo cáo Night 001 giải thích sai chỗ này, đã đính chính.
2. **Chỉ chừa một cột trắng trong 64 token** đã còn {{PC.cer('D0_grid_31col_64','human')}}. So với mức đó, chữ học của Night 001 ({{PC.cer('A_grid_64','s0')}}) giảm khoảng một nửa lỗi, không phải hai phần ba.
3. **Token trắng có chứa chữ.** Thay token trắng bằng của trang khác thì lỗi từ {{WH.cer('strip','human')}} lên {{WH.cer('blank_tokens_of_another_page','human')}}, và {{pct(whose['share'])}} chữ đọc sai trùng đúng chữ cùng chỗ của trang kia (trang không liên quan: {{pct(whose_control['share'])}}).
4. **Mã thuộc về patch 16 px:** dời đúng 16 px vẫn đọc được ({{PC.cer('E_moved16_85','s0')}}), dời 4 px thì hỏng ({{PC.cer('C_moved4_85','s0')}}).
5. **Chuyển model (chữ Night 001, so với font tốt nhất của chính model đó, 64 token).** 2B 4-bit: {{LA['2b4bit'].cer('clean','s0')}} / {{LA['2b4bit'].cer('clean','human')}}, còn lợi thế. 2B-Thinking: {{LA['thinking'].cer('clean','s0')}} / {{LA['thinking'].cer('clean','human')}}, mất lợi thế rõ ràng. 4B: {{LA['4b'].cer('clean','s0')}} / {{LA['4b'].cer('clean','human')}}, chỉ còn hai điểm. Gọi đúng là **mã cho một checkpoint**, đọc được trong cùng họ nhưng không còn tốt hơn hẳn.

## 4. Những gì run này chưa chứng minh

- Không loại trừ một lợi thế nhỏ của ký hiệu: 120 trang và hai seed chưa đủ để thấy chênh lệch cỡ hai điểm.
- `SIGNS WIN` đã ngoài tầm với từ đầu: gain trên abstract là {{round(gain('H'),2)}}, dưới mức 1,5. Mình ghi điều này trước khi huấn luyện và không dời ngưỡng.
- "Chữ nhỏ tiết kiệm token" không phải phát hiện của mình. [FICO](https://aclanthology.org/2026.findings-acl.1758/) đã đo cùng model này: 34% lỗi trên trang khoảng 1.600 token. Trang của mình ngắn hơn nhiều (khoảng 90 token), nên đừng suy ra cho tài liệu dài.
- Chuyện token trắng mới thấy ở một font, một kiểu trang, một model, trên validation. Gần nhất là [2612.06293](https://arxiv.org/abs/2612.06293), về thông tin vật thể nằm trong token xung quanh nó.
- S512 và phép thử "bỏ qua pixel" (§5.4) không chạy vì thiếu giờ.
@@MISSING@@

## 5. Audit và agent

- **Lỗi huấn luyện.** Với learning rate 0,03, cả hai nhánh từng đột ngột thành không đọc được; L seed 0 không hồi lại. Trước khi mở test, mình cho L và S cùng hai mức learning rate rồi chọn trên validation. L được lợi 1,1 điểm, S không đổi.
- **Codex 1 (audit 1, đáng tiền nhất).** Tìm ra phép đo dung lượng vẽ sai ký hiệu, và một kiểu chữ thường tốt hơn hẳn của mình (3,1% xuống 1,8%). Nó cũng nghĩ ra phép thử ba trang cho token trắng.
- **Codex 2 (audit 2).** Tính lại từ dữ liệu thô bằng code riêng, không biết kết luận của mình: cùng phán quyết, các số khớp. @@AUDITB@@
- **Muse.** Ba lượt tìm tài liệu; số nó trích đều đúng khi mình đối chiếu toàn văn, nhưng nó sót một bài (FocusVTC). **Kiro**: xác nhận không có bug ở phép thử token trắng; ý tưởng còn lại ít dùng được.

## 6. Bước tiếp theo

Theo §7: không dành thêm đêm nào cho việc tiết kiệm token với model này. Còn lại là một bài đo lường, và **Night 001 cộng Phase A chưa đủ cho bài đó**. Phần đáng theo nhất là token trắng: encoder viết chữ của trang vào các token trắng bên cạnh, và model đọc được chúng. Trước hết phải lặp lại trên trang mới với font thứ hai, khoảng 4 phút:

```bash
.venv/bin/python -m lc.blank 60 parts 300 1 && .venv/bin/python -m lc.whose parts
```

Nếu ở hàng 2 và hàng 8, chữ sai không còn trùng với trang cho token hàng dưới (lần đầu: 20 đến 24%, trang không liên quan khoảng 3%), thì bỏ luôn hướng này. Nếu lặp lại được, làm tiếp trên 4B.

**Nhờ Loc một việc:** tắt lịch `Muse Inbox worker` ở muse.ai, nó vẫn chạy mỗi phút mà không còn nối vào đâu.
