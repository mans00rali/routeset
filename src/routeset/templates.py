"""Complaint templates with slot fillers, grouped by true queue.

Each queue has "clear" templates that use lexicon vocabulary and one "vague" template that uses
almost none. Fraud has a second group written in card-dispute vocabulary: those complaints are
the planted confusion the scorer gets wrong.
"""

from __future__ import annotations

MERCHANTS = [
    "Northgate Electronics",
    "Brightway Travel",
    "Harbor Home Supply",
    "Corner Pantry",
    "Lumen Streaming",
    "Redwood Outfitters",
    "Fastlane Auto Parts",
    "Pixel Hub",
    "Greenleaf Garden Centre",
    "Skyline Airlines",
    "Orbit Fitness",
    "Tidewater Books",
]
PRODUCTS = ["current account", "savings account", "credit card", "debit card", "business account"]
BRANCHES = ["Kingsway", "Market Square", "Eastfield", "Riverside", "Old Town", "Westgate"]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

OPENERS = [
    "",
    "",
    "Hello, ",
    "To whom it may concern, ",
    "I am writing to complain. ",
    "Complaint: ",
    "Good morning, ",
]
CLOSERS = [
    "",
    "",
    " Please fix this.",
    " I expect a reply within {days} days.",
    " This is the second time I have raised it.",
    " I would like a written answer.",
    " Thank you for looking into it.",
]

# Clear templates: (weight, text). Vague templates carry a lower weight and little vocabulary.
CLEAR: dict[str, list[str]] = {
    "card_disputes": [
        "I was charged twice by {merchant} for {amount} on {date} and they will not refund me.",
        "My order from {merchant} never arrived and I want to dispute the {amount} charge.",
        "There is a charge I don't recognise from {merchant} for {amount} on my card statement.",
        "I cancelled the subscription I cancelled with {merchant} in {month} but they "
        "still took {amount}.",
        "{merchant} billed the wrong amount, {amount} instead of the agreed price. I "
        "want a chargeback.",
        "The goods from {merchant} were not delivered and the merchant refuses a refund "
        "of {amount}.",
        "I need to dispute {amount} taken on {date}; the cancelled order from {merchant} "
        "was billed anyway.",
        "A charge I don't recognise for {amount} appeared on {date} and {merchant} says "
        "it is not theirs.",
    ],
    "fees": [
        "I was hit with an overdraft fee of {amount} on {date} even though I had a "
        "pending deposit.",
        "My {product} has a monthly fee of {amount} that nobody told me about and I want "
        "it waived.",
        "You charged an annual fee of {amount} after promising there would be none.",
        "Withdrawing cash from a partner machine cost me an ATM fee of {amount} on {date}.",
        "A late fee of {amount} was added although I paid before {date}. Please waive it.",
        "A foreign transaction fee of {amount} was applied to a purchase at {merchant}.",
        "There is a maintenance fee of {amount} on my {product} statement and I was "
        "charged a fee twice.",
    ],
    "account_access": [
        "I am locked out of online banking since {date} and the password reset email never comes.",
        "I can't log in to the app, the verification code is never delivered to my phone.",
        "My {product} is frozen and the two factor prompt keeps failing at login.",
        "The security code step rejects me every time, so I am locked out of my account.",
        "After the update my login stopped working and the password reset loops back to the start.",
        "Online banking says my account frozen for review but no one has told me why.",
        "I keep getting locked after the verification code expires before I can type it.",
    ],
    "payments_transfers": [
        "The wire transfer of {amount} I sent on {date} hasn't arrived and the recipient "
        "is waiting.",
        "My bill payment of {amount} shows payment pending for {days} days now.",
        "The standing order for {amount} was not made this month and my landlord is chasing me.",
        "A direct debit of {amount} was taken twice by the utility on {date}.",
        "I sent the transfer to the wrong account number and the bank will not recall "
        "it. It was {amount}.",
        "The recipient never saw my payment of {amount}; the transfer shows as complete "
        "on your side.",
        "A payment pending since {date} has blocked {amount} of my balance.",
    ],
    "loans": [
        "You declined my application for a personal loan of {amount} without a clear reason.",
        "My auto loan interest rate went up although my loan application said it was fixed.",
        "I asked for a payoff figure on {date} and the loan statement still shows "
        "{amount} too much.",
        "The repayment schedule for my personal loan does not match what I signed.",
        "I want to refinance the loan but nobody answers about the interest rate.",
        "The loan application for {amount} has been stuck for {days} days.",
        "Early repayment of my auto loan was charged extra and the payoff total is wrong.",
    ],
    "mortgage_servicing": [
        "My mortgage payment of {amount} was applied late and the servicer charged extra.",
        "The escrow account was increased by {amount} with no explanation, an escrow "
        "shortage I dispute.",
        "I asked for forbearance on my mortgage after losing my job and the servicer ignores me.",
        "The servicer paid my property tax twice from escrow, {amount} each time.",
        "I got a foreclosure warning although my mortgage payment cleared on {date}.",
        "The homeowner's insurance premium was taken from escrow but the servicer shows it unpaid.",
        "My mortgage statement lists {amount} of escrow I never agreed to.",
    ],
    "credit_reporting": [
        "My credit report shows a late payment of {amount} that I paid on time.",
        "The credit score dropped {days} points after a hard inquiry I never authorised.",
        "A credit bureau lists a collection account for {merchant} that is not mine.",
        "The inaccurate balance on my credit report has not been removed from my report "
        "after {days} days.",
        "Your reporting to the credit bureau is inaccurate and ruined my credit score.",
        "I found a hard inquiry on {date} on my credit report from a lender I never contacted.",
        "Please have the collection account removed from my report; it was settled in {month}.",
    ],
    "customer_service": [
        "I was on hold for {days} hours and then the call centre hung up on me.",
        "The agent at the {branch} branch was rude and refused to look at my case.",
        "No one called back after I was promised an answer by {date}, a long wait time overall.",
        "My email went unanswered for {days} weeks and customer service keeps transferring me.",
        "I was transferred four times and the agent finally hung up.",
        "The wait time at the {branch} branch was two hours and the staff were rude.",
        "Customer service said someone would call, but no one called back.",
    ],
    "fraud": [
        "I am a victim of identity theft; someone opened a credit card in my name on {date}.",
        "My phone number was moved in a sim swap and the {product} was emptied of {amount}.",
        "I received a phishing text and gave my details; {amount} has gone out of my account.",
        "Someone was impersonating your bank on the phone and I lost {amount} to a scam.",
        "There was unauthorised access to my online banking and {amount} was sent abroad "
        "on {date}.",
        "My account was hacked and a fraudulent payment of {amount} left on {date}.",
        "My card was stolen at {merchant} and used for fraudulent purchases totalling {amount}.",
    ],
}

# Fraud written the way a card dispute is written (the planted confusion).
FRAUD_AS_DISPUTE = [
    "There is a charge I don't recognise from {merchant} for {amount} on {date}.",
    "A charge I don't recognise for {amount} appeared on my card statement on {date}.",
    "I see a charge I don't recognise on {date}, {amount} at a merchant I have never used.",
    "{merchant} billed {amount} on {date}, a charge I don't recognise, and I want it reversed.",
]
# Optional extra sentence on some disguised fraud complaints: weak fraud cues only.
FRAUD_WEAK_CUES = [
    " I did not make this and I think someone has my card details.",
    " Someone has my card details, I never gave them out.",
    " I did not make this purchase.",
]

VAGUE: dict[str, list[str]] = {
    "card_disputes": ["Something is wrong with a purchase on {date} for {amount}."],
    "fees": ["I do not understand why my balance is {amount} lower than I expected."],
    "account_access": ["I cannot get into my {product} since {date} and need help."],
    "payments_transfers": ["Money I sent on {date}, {amount}, did not end up where it should."],
    "loans": ["The borrowing arrangement I took out has not gone as agreed, about {amount}."],
    "mortgage_servicing": ["My home account has a problem with a {amount} amount since {date}."],
    "credit_reporting": ["What is on file about me is wrong and it is costing me."],
    "customer_service": ["I am unhappy with how I was treated when I asked about my {product}."],
    "fraud": ["I think something is not right with my {product}; {amount} is missing."],
}
VAGUE_SHARE = 0.07
