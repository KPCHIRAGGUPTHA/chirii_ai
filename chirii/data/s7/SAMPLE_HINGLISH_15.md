# Sample of 15 Hinglish template sentences (5 Dec, before training)

From the training data, one per type, drawn at random (seed 20261205) from the Hinglish code-template sentences, none from a check sample. Every Hinglish reader sentence is now a code template on the same item the 7B was given; the 7B's own Hinglish is gone. Monthly bills and income come from the same template set (20 Hinglish phrasings each).

| # | id | type | sentence | item (what the reader must output) | owner |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | r2139 | someone_comes | Painter 5th March ko raat 9:45 baje aayega. | `{"kind": "appointment", "date": "2029-03-05", "time": "21:45"}` | |
| 2 | r611 | note | Dhyaan rakhna, Wi-Fi ka password router ke peeche likha hai. | `{"kind": "note"}` | |
| 3 | r3821 | plain_appointment | 16th Dec ko raat 9:15 baje pe doctor visit hai, late mat hona. | `{"kind": "appointment", "date": "2027-12-16", "time": "21:15"}` | |
| 4 | r144 | keep_ready | Rs 2,950 cash rakhna 22nd June ko, doodhwale ka payment hai. | `{"kind": "bill", "date": "2028-06-22", "amount": 2950}` | |
| 5 | r1188 | repeat_weekdays | Cricket practice ka time: har Tue aur Fri 7 pm. | `{"kind": "routine", "time": "19:00", "weekdays": ["Tuesday", "Friday"]}` | |
| 6 | r1741 | update_moved_date | Bank visit reschedule hua, ab 14th November ko hai. | `{"kind": "update", "date": "2026-11-14", "action": "moved"}` | |
| 7 | r517 | update_changed_amount | Mahalaxmi Wholesale ka bill correct amount Rs. 66600. | `{"kind": "update", "amount": 66600, "action": "changed"}` | |
| 8 | r4140 | dated_important_date | Is baar Omkar ka birthday 8 July ko hai. | `{"kind": "important_date", "date": "2028-07-08"}` | |
| 9 | r2613 | deadline | 30th Apr tak leave ke liye apply karna hai. | `{"kind": "task", "date": "2026-04-30"}` | |
| 10 | r3288 | dated_exam | Reminder: unit test Feb 13 ko. | `{"kind": "exam", "date": "2027-02-13"}` | |
| 11 | r1228 | receivable | Jun 11 ko Pooja se ₹12200 lene hain. | `{"kind": "receivable", "date": "2028-06-11", "amount": 12200}` | |
| 12 | r453 | plain_bill | Tuition fees: Rs 19,200, due January 7. | `{"kind": "bill", "date": "2030-01-07", "amount": 19200}` | |
| 13 | r2547 | update_cancelled | Mess fee cancel, list se hata do. | `{"kind": "update", "action": "cancelled"}` | |
| 14 | r1075 | update_moved_time | Blood test at the lab ka naya time subah 9:30 baje hai. | `{"kind": "update", "time": "09:30", "action": "moved"}` | |
| 15 | r755 | owe_by_me | Kiran ko ₹2650 15th January tak lautane hain. | `{"kind": "bill", "date": "2028-01-15", "amount": 2650}` | |
