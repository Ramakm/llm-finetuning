"""Twelve short help pages, all made up, plus questions that name their page by index.

Pages 0-5 are printed in the notes; the rest are ours. TRAIN_Q and TEST_Q never share a question.
"""
PAGES = [
    "Refunds: money goes back to your bank within 7 days after we collect the product.",
    "Warranty: every product is covered for 2 years. Rust and broken glass are not covered.",
    "Delivery: orders arrive in 3 to 5 days. Hill towns can take 8 days.",
    "Installation: geysers and purifiers are fitted free. Ceiling fans cost 250 rupees to fit.",
    "Filter change: change the purifier filter every 6 months. A new filter costs 900 rupees.",
    "Fridge care: leave 10 cm of space behind the fridge and defrost it once a month.",
    "Geyser safety: switch the geyser off at the plug before cleaning. Never use it if it sparks.",
    "Mixer use: do not run the mixer for more than 10 minutes. Let it cool for 5 minutes.",
    "Washing machine care: run an empty hot wash every month and keep the door open after use.",
    "Exchange: bring an old appliance and get up to 2000 rupees off a new one.",
    "Payment: you can pay by UPI, card, or cash on delivery. Orders above 5000 rupees can use EMI.",
    "Contact: call the help desk from 9 am to 8 pm, Monday to Saturday.",
]

TRAIN_Q = [
    ("How many days does a refund take?", 0), ("When is the money returned to my bank?", 0),
    ("How long is the warranty?", 1), ("Is rust covered by the warranty?", 1),
    ("How long does delivery take?", 2), ("When will my order arrive in a hill town?", 2),
    ("Is geyser installation free?", 3), ("What does it cost to fit a ceiling fan?", 3),
    ("How often should I change the purifier filter?", 4), ("Price of a new filter?", 4),
    ("How much space should I leave behind the fridge?", 5), ("How often do I defrost the fridge?", 5),
    ("How do I clean the geyser safely?", 6), ("The geyser sparks, can I still use it?", 6),
    ("How long can I run the mixer?", 7), ("Does the mixer need to cool down?", 7),
    ("How do I keep the washing machine clean?", 8), ("Should I leave the washer door open?", 8),
    ("Can I exchange my old appliance?", 9), ("How much do I get for an old appliance?", 9),
    ("Which payment methods do you take?", 10), ("Is EMI available?", 10),
    ("What are the help desk hours?", 11), ("Can I call on Sunday?", 11),
]

TEST_Q = [
    ("I sent the fan back, when does the cash reach my account?", 0),
    ("The glass shelf cracked, will you pay?", 1),
    ("I live in Shimla, how long will it take to arrive?", 2),
    ("Someone to put up my new fan, how much?", 3),
    ("My water tastes odd, is it time for a new cartridge?", 4),
    ("There is thick ice in the freezer, what should I do?", 5),
    ("I want to wipe the water heater, is that dangerous?", 6),
    ("My grinder gets very hot while making paste.", 7),
    ("The laundry drum has a bad smell.", 8),
    ("Will you take my ten year old refrigerator and cut the price?", 9),
    ("May I settle the bill in monthly parts?", 10),
    ("Is anyone there to talk to me at 7 in the evening?", 11),
]
