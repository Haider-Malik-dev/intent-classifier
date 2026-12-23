# Most confused intent pairs: tfidf-logreg

Test-set errors between two intents, counting both directions. Up to three misclassified test messages are shown per pair.

| Intent A | Intent B | A predicted as B | B predicted as A | Total |
|---|---|---:|---:|---:|
| top_up_failed | top_up_reverted | 4 | 5 | 9 |
| verify_my_identity | why_verify_identity | 7 | 2 | 9 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 | 4 | 8 |
| card_payment_wrong_exchange_rate | wrong_exchange_rate_for_cash_withdrawal | 2 | 5 | 7 |
| unable_to_verify_identity | verify_my_identity | 6 | 1 | 7 |
| card_acceptance | card_not_working | 6 | 0 | 6 |
| get_physical_card | pin_blocked | 2 | 4 | 6 |
| getting_virtual_card | virtual_card_not_working | 0 | 6 | 6 |
| pending_top_up | top_up_failed | 5 | 1 | 6 |
| balance_not_updated_after_bank_transfer | pending_transfer | 2 | 3 | 5 |

## top_up_failed / top_up_reverted

- "My top-up showed as complete, but it's no longer there! What's going on here?" (top_up_reverted predicted as top_up_failed)
- "Hi, i don't know what's going on i've just paid for my top up twice by accident can you help me get a refund please." (top_up_reverted predicted as top_up_failed)
- "The app wouldn't accept my top up." (top_up_reverted predicted as top_up_failed)

## verify_my_identity / why_verify_identity

- "What other methods are there to verify my identity?" (why_verify_identity predicted as verify_my_identity)
- "Do I need to verify my identity?" (why_verify_identity predicted as verify_my_identity)
- "What do you need to verify my identity?" (verify_my_identity predicted as why_verify_identity)

## balance_not_updated_after_bank_transfer / transfer_not_received_by_recipient

- "The transfer I did hasn't arrived" (transfer_not_received_by_recipient predicted as balance_not_updated_after_bank_transfer)
- "how long do money transfers take?" (transfer_not_received_by_recipient predicted as balance_not_updated_after_bank_transfer)
- "I transferred some money but the receiver can't pick it up for some reason." (transfer_not_received_by_recipient predicted as balance_not_updated_after_bank_transfer)

## card_payment_wrong_exchange_rate / wrong_exchange_rate_for_cash_withdrawal

- "The exchange rate seems off on this transaction" (card_payment_wrong_exchange_rate predicted as wrong_exchange_rate_for_cash_withdrawal)
- "How can I check the exchange rate applied to my transaction?" (card_payment_wrong_exchange_rate predicted as wrong_exchange_rate_for_cash_withdrawal)
- "Can you look to make sure the exchange rate is correct" (wrong_exchange_rate_for_cash_withdrawal predicted as card_payment_wrong_exchange_rate)

## unable_to_verify_identity / verify_my_identity

- "I can't verify my ID." (unable_to_verify_identity predicted as verify_my_identity)
- "I can't verify my identity." (unable_to_verify_identity predicted as verify_my_identity)
- "What do i need to verify my id?" (unable_to_verify_identity predicted as verify_my_identity)

## card_acceptance / card_not_working

- "I am traveling to Germany, Will I be able to use my card there?" (card_acceptance predicted as card_not_working)
- "Where should my card work?" (card_acceptance predicted as card_not_working)
- "Can I make online purchases with my card?" (card_acceptance predicted as card_not_working)

## get_physical_card / pin_blocked

- "Where can I view my PIN?" (pin_blocked predicted as get_physical_card)
- "Will you reinstate my PIN?" (pin_blocked predicted as get_physical_card)
- "Can I reactivate my PIN?" (pin_blocked predicted as get_physical_card)

## getting_virtual_card / virtual_card_not_working

- "Why is my virtual card is being declined?" (virtual_card_not_working predicted as getting_virtual_card)
- "Why was my virtual card declined when attempting to setup automatic billing?" (virtual_card_not_working predicted as getting_virtual_card)
- "I cannot make transactions with my virtual card." (virtual_card_not_working predicted as getting_virtual_card)

## pending_top_up / top_up_failed

- "My card was topped this morning but I can't see the funds. Why didn't it complete?" (pending_top_up predicted as top_up_failed)
- "I've already topped up, but I cannot see the funds being available. What happened?" (pending_top_up predicted as top_up_failed)
- "OMG!  I'm trying to load my card and it wont top up!  I desperately need the money either on my card or in my bank, where is it?" (pending_top_up predicted as top_up_failed)

## balance_not_updated_after_bank_transfer / pending_transfer

- "Why is my transfer not done yet?" (pending_transfer predicted as balance_not_updated_after_bank_transfer)
- "Someone transferred money to me and it doesn't show" (pending_transfer predicted as balance_not_updated_after_bank_transfer)
- "Why is a money transfer not showing?" (pending_transfer predicted as balance_not_updated_after_bank_transfer)
