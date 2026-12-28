@@LEAD@@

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

@@READ@@

![Cùng một đoạn ở H, L và S](run002_passage.png)

*Trang có CER trung vị của ba nhánh, không chọn bằng tay. Xanh là đúng, đỏ là sai.*

![40 ký hiệu dùng nhiều nhất, trước và sau khi học](run002_signs.png)

## 2. Thử thêm trên các bộ chữ đã học xong

| CER | H | L seed 0 / 1 | S256 seed 0 / 1 |
|---|---|---|---|
| Model 4-bit | {{FB.cer('fourbit','H')}} | {{FB.cer('fourbit','L_s0')}} / {{FB.cer('fourbit','L_s1')}} | {{FB.cer('fourbit','S256_s0')}} / {{FB.cer('fourbit','S256_s1')}} |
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

@@REST@@
