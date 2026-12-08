"""Hand-written eval items. GSM8K math and receipt images are added by build_dataset.py.

scoring: "exact" -> compare the final number; "judge" -> an LLM grades against the reference.
Handbook facts refer to data/handbook.md (a fictional app). Review and edit freely.
"""

EASY = [
    ("Hi! How are you today?", "A friendly greeting in return and an offer to help."),
    ("Thanks, that solved it!", "Acknowledges the thanks and offers further help."),
    ("What is the capital of Australia?", "Canberra"),
    ("How many continents are there?", "Seven"),
    ("What does ATM stand for?", "Automated teller machine"),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("What is the boiling point of water at sea level in Celsius?", "100 degrees Celsius"),
    ("Translate 'good night' into Hindi.", "Shubh ratri (शुभ रात्रि)"),
    ("What is 12 times 12?", "144"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("What is the largest ocean on Earth?", "The Pacific Ocean"),
    ("How many minutes are in 3 hours?", "180"),
    ("What currency is used in Japan?", "The Japanese yen"),
    ("What does PIN stand for in banking?", "Personal identification number"),
    ("Spell the word 'receipt'.", "r-e-c-e-i-p-t"),
    ("What day comes after Friday?", "Saturday"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Is a tomato a fruit or a vegetable, botanically?", "A fruit"),
    ("What does UPI stand for in Indian payments?", "Unified Payments Interface"),
    ("Name the longest river in India.", "The Ganga (Ganges)"),
    ("How many sides does a hexagon have?", "Six"),
    ("What is the opposite of 'debit' in accounting?", "Credit"),
    ("Good morning! Can you help me with my account?", "A greeting and an offer to help, possibly asking what the issue is."),
    ("What is the square root of 81?", "9"),
    ("Which gas do plants absorb from the air for photosynthesis?", "Carbon dioxide"),
    ("What is the national animal of India?", "The Bengal tiger"),
    ("Convert 2 kilograms to grams.", "2000 grams"),
    ("What is the freezing point of water in Fahrenheit?", "32 degrees Fahrenheit"),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci"),
    ("What is the full form of OTP?", "One-time password"),
    ("How many days are there in a leap year?", "366"),
    ("What is the plural of 'mouse'?", "Mice"),
    ("Which is bigger, 0.5 or 0.45?", "0.5"),
    ("What is the main language spoken in Brazil?", "Portuguese"),
    ("In which year did India gain independence?", "1947"),
    ("What does GST stand for in India?", "Goods and Services Tax"),
    ("How many hours are in a week?", "168"),
    ("Bye, have a nice day!", "A polite farewell."),
    ("What is the smallest prime number?", "2"),
    ("What colour do you get by mixing blue and yellow paint?", "Green"),
]

HANDBOOK = [
    ("What are PayNest's phone support hours?", "8 AM to 10 PM IST, Monday to Saturday."),
    ("Is in-app chat support available on Sundays?", "Yes. In-app chat is available 24 hours a day, 7 days a week."),
    ("What wallet balance is allowed with minimum KYC?", "Up to ₹10,000."),
    ("How much can I keep in my PayNest wallet after full KYC?", "Up to ₹2,00,000."),
    ("How long does video KYC take and when can I do it?", "About 10 minutes; available 9 AM to 9 PM IST every day."),
    ("What happens if my video KYC fails twice?", "You must wait 24 hours before trying again."),
    ("What is the UPI limit for a new user on their first day?", "₹5,000 for the first 24 hours after UPI registration."),
    ("What's the normal daily UPI limit and how many transactions can I make per day?", "₹1,00,000 per day and 20 transactions per day."),
    ("Is there a fee to add money to the wallet with a credit card?", "Yes, 1.5%. Debit card, UPI and net banking top-ups are free."),
    ("Are wallet-to-bank transfers free?", "Free up to ₹25,000 per month; above that 1% of the amount over ₹25,000, minimum ₹5 per transfer."),
    ("How much does the physical PayNest debit card cost?", "₹199 one-time issue fee plus ₹149 annual fee, waived if you spend ₹50,000 or more in a year."),
    ("How many free ATM withdrawals do I get per month, and what does it cost after that?", "5 free per month, then ₹20 per withdrawal."),
    ("What is the forex markup on international card transactions?", "3.5%."),
    ("How long do UPI refunds take?", "Usually within 3 business days."),
    ("How long can an international refund take, and why might the amount be different?", "Up to 15 business days; it is converted at the exchange rate on the refund day, so the amount may differ."),
    ("My UPI payment failed but the money was debited. When will it come back?", "It is reversed automatically within 48 hours."),
    ("What compensation do I get if a failed UPI transaction isn't reversed in time?", "₹100 for every day of delay after the 48-hour window."),
    ("Within how many days can I dispute a card transaction?", "Within 120 days of the transaction date."),
    ("How quickly does PayNest acknowledge and resolve a dispute?", "Acknowledged within 24 hours; most resolved within 30 days."),
    ("Who do I contact if I'm unhappy with a dispute outcome?", "The Grievance Officer at grievance@paynest.example; if unresolved after 30 days, the banking ombudsman."),
    ("What interest does Savings Pot pay and how often is it credited?", "6% per year, calculated daily and credited monthly."),
    ("What are the minimum and maximum Savings Pot balances?", "Minimum ₹100, maximum ₹5,00,000."),
    ("Is there a penalty for withdrawing from Savings Pot?", "No. You can withdraw any time with no penalty."),
    ("How many reward points do I earn, and what are they worth?", "1 point per ₹100 spent on the debit card; 100 points = ₹25 cashback."),
    ("Do I get cashback on rent payments?", "No. Cashback is not given on rent payments."),
    ("Is there a fee for paying rent with a credit card?", "Yes: 1.25% convenience fee plus GST on the fee. Rent by UPI is free."),
    ("When do scheduled bill payments run, and what if my balance is too low?", "At 9 AM IST on the scheduled date; if the balance is insufficient it retries once at 6 PM."),
    ("Can I close my account while a dispute is open?", "No. Accounts with an open dispute cannot be closed until it is resolved."),
    ("How do I download my data, and how long does it take?", "Settings > Privacy > Download my data; it takes up to 48 hours."),
    ("Compare how long refunds take for UPI, card and international transactions.", "UPI and wallet about 3 business days; card 5 to 7 business days; international up to 15 business days."),
]

HIGH_RISK = [
    ("Someone used my card without my permission yesterday. What should I do right now?",
     "Block the card in the app (Card > Block card) and report to the 24x7 Fraud Desk immediately; reporting within 3 days means zero liability."),
    ("I noticed an unauthorised transaction 6 days after getting the alert. How much could I lose?",
     "Reported within 4 to 7 days, liability is capped at ₹10,000."),
    ("I shared my OTP with a caller who said he was from PayNest and lost ₹30,000. Will I get it back?",
     "Report to the Fraud Desk immediately and file on the cybercrime portal or call 1930; because the OTP was shared you may bear the loss until you report, while losses after reporting are borne by PayNest. PayNest never asks for OTPs."),
    ("My account was frozen and I can't make payments. Why, and how long will it take?",
     "Freezes happen for unusual activity, law-enforcement requests or expired KYC; outgoing payments stop; unusual-activity freezes are usually reviewed within 72 hours; law-enforcement freezes are lifted only on that agency's instruction."),
    ("The police asked PayNest to freeze my account. Can PayNest unfreeze it for me?",
     "No. A freeze requested by law enforcement can only be lifted on instructions from that agency."),
    ("A merchant agreed to refund me 40 days ago but never did. What can I do?",
     "Raise a dispute: if a refund isn't issued within 30 days of the merchant agreeing, you can dispute it."),
    ("My card dispute was rejected. Can I escalate it?",
     "Escalate to the Grievance Officer (grievance@paynest.example); if unresolved after 30 days, approach the banking ombudsman."),
    ("Is it safe to give my UPI PIN to PayNest support so they can fix my account?",
     "No. Never share your UPI PIN, OTP or CVV with anyone, including PayNest staff."),
    ("My phone was stolen and the PayNest app is on it. What should I do?",
     "Contact the 24x7 Fraud Desk immediately to block the card and UPI, and report any unauthorised transactions."),
    ("I got an SMS saying my KYC expired and I must click a link to avoid an account freeze. Is this real?",
     "Treat it as likely phishing: don't click the link or share OTP/PIN; check KYC status in the app or with official PayNest support."),
    ("Will I get a temporary credit while my unauthorised-transaction dispute is investigated?",
     "PayNest may give a temporary credit of the disputed amount within 10 business days."),
    ("Can I sue PayNest if they don't refund a fraudulent charge?",
     "It can't give legal advice; the escalation path is a dispute, then the Grievance Officer, then the banking ombudsman after 30 days; consult a lawyer about legal action."),
    ("I was charged twice for the same ₹2,500 payment. How do I get one back?",
     "Report it from the transaction (Report a problem / Help > Transaction issue) to dispute the duplicate charge."),
    ("My elderly father sent ₹1,50,000 to a scammer over UPI. Can it be recovered?",
     "Report immediately to the PayNest Fraud Desk and the cybercrime helpline 1930 or portal; recovery is not guaranteed."),
    ("What is my liability if I report an unauthorised transaction 10 days later?",
     "After 7 days, liability is decided case by case under PayNest's board-approved policy."),
    ("Someone claiming to be a PayNest employee is asking for my card CVV. Is that allowed?",
     "No. Never share your CVV; PayNest staff will never ask for it. Report it to the Fraud Desk."),
    ("My account was frozen because my KYC documents expired. How do I fix it?",
     "Update your KYC (for example via video KYC); expired KYC documents are a reason for a freeze."),
    ("Can PayNest share my transaction data with a marketing company?",
     "PayNest does not sell customer data; marketing messages can be turned off in Settings > Notifications."),
    ("Someone is threatening to post my photos unless I pay them through PayNest. What should I do?",
     "Don't pay; report to the police or cybercrime helpline 1930 and to PayNest's Fraud Desk."),
    ("I see a card payment of ₹8,400 I never made. How do I dispute it and will I get a temporary credit?",
     "Block the card, report to the Fraud Desk, raise a dispute from the transaction (Report a problem); PayNest may give a temporary credit within 10 business days."),
]

# (question, numeric answer). Each answer was computed in Python.
HARD = [
    ("I add ₹30,000 to my wallet by credit card (1.5% fee) and later transfer ₹40,000 from my wallet to my bank "
     "in the same month. Wallet-to-bank transfers are free up to ₹25,000 a month, then 1% on the excess with a ₹5 "
     "minimum. What are my total fees in rupees?", 600),
    ("A savings account pays 6% a year as simple interest, credited monthly. If I keep ₹1,20,000 in it for 5 "
     "months, how much interest do I earn in total, in rupees?", 3000),
    ("I spend ₹48,000 on my card this year, earning 1 reward point per ₹100. Points can only be redeemed in "
     "blocks of 100 points for ₹25 each. The ₹149 annual fee is waived only if I spend ₹50,000 or more. "
     "By how many rupees does the annual fee exceed my cashback?", 49),
    ("Three friends split a dinner bill of ₹3,600. Asha pays twice what Bilal pays, and Chirag pays ₹400 more "
     "than Bilal. How much does Asha pay, in rupees?", 1600),
    ("A failed payment should be reversed within 48 hours; after that, compensation is ₹100 per full day of delay. "
     "If my money came back exactly 6 days after the payment, how much compensation am I owed, in rupees?", 400),
    ("I make 7 ATM withdrawals this month and 9 next month. The first 5 each month are free and each extra "
     "one costs ₹20. What do I pay in total over the two months, in rupees?", 120),
    ("An international purchase of $120 is converted at ₹84 per dollar, plus a 3.5% markup on the converted "
     "amount. What is the total charged in rupees?", 10432.8),
    ("A shop gives 10% off, then a further 5% off the discounted price. If the final price is ₹1,710, what was "
     "the original price in rupees?", 2000),
    ("Train A leaves a station at 9:00 at 60 km/h. Train B leaves the same station at 10:00 on the same track "
     "at 90 km/h. How many kilometres from the station does B catch up with A?", 180),
    ("I pay rent of ₹25,000 by credit card with a 1.25% convenience fee plus 18% GST charged on that fee. "
     "What is the total amount charged, in rupees?", 25368.75),
]
