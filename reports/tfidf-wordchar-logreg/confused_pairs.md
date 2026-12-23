# Most confused intent pairs: tfidf-wordchar-logreg

Test-set errors between two intents, counting both directions. Up to three misclassified test messages are shown per pair.

| Intent A | Intent B | A predicted as B | B predicted as A | Total |
|---|---|---:|---:|---:|
| top_up_failed | top_up_reverted | 4 | 3 | 7 |
| unable_to_verify_identity | why_verify_identity | 3 | 3 | 6 |
| verify_my_identity | why_verify_identity | 4 | 2 | 6 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 | 1 | 5 |
| card_arrival | card_delivery_estimate | 3 | 2 | 5 |
| get_disposable_virtual_card | virtual_card_not_working | 0 | 5 | 5 |
| pending_top_up | top_up_failed | 5 | 0 | 5 |
| balance_not_updated_after_bank_transfer | pending_transfer | 3 | 1 | 4 |
| card_not_working | pin_blocked | 1 | 3 | 4 |
| card_payment_wrong_exchange_rate | wrong_exchange_rate_for_cash_withdrawal | 2 | 2 | 4 |

## top_up_failed / top_up_reverted

- "The app wouldn't accept my top up." (top_up_reverted predicted as top_up_failed)
- "I believe my money did not go through with my top up, was there a problem on your end?" (top_up_reverted predicted as top_up_failed)
- "On my last transaction it seem that my top-up was not successful." (top_up_reverted predicted as top_up_failed)

## unable_to_verify_identity / why_verify_identity

- "I'd rather not verify my identity." (why_verify_identity predicted as unable_to_verify_identity)
- "I won't verify my identity." (why_verify_identity predicted as unable_to_verify_identity)
- "I do not wish to verify my identity." (why_verify_identity predicted as unable_to_verify_identity)

## verify_my_identity / why_verify_identity

- "What other methods are there to verify my identity?" (why_verify_identity predicted as verify_my_identity)
- "Do I need to verify my identity?" (why_verify_identity predicted as verify_my_identity)
- "What do you need for my identity check?" (verify_my_identity predicted as why_verify_identity)

## balance_not_updated_after_bank_transfer / transfer_not_received_by_recipient

- "how long do money transfers take?" (transfer_not_received_by_recipient predicted as balance_not_updated_after_bank_transfer)
- "I didn't get the money I transferred" (balance_not_updated_after_bank_transfer predicted as transfer_not_received_by_recipient)
- "I transferred some money but I think it has gotten lost somewhere." (balance_not_updated_after_bank_transfer predicted as transfer_not_received_by_recipient)

## card_arrival / card_delivery_estimate

- "When will I get my card?" (card_arrival predicted as card_delivery_estimate)
- "How long does a card delivery take?" (card_arrival predicted as card_delivery_estimate)
- "How do I know when my card will arrive?" (card_arrival predicted as card_delivery_estimate)

## get_disposable_virtual_card / virtual_card_not_working

- "Why is my disposable virtual card being denied?" (virtual_card_not_working predicted as get_disposable_virtual_card)
- "My disposable virtual card is broken." (virtual_card_not_working predicted as get_disposable_virtual_card)
- "Why did the disposable virtual card which I used to pay a gym subscription get denied?" (virtual_card_not_working predicted as get_disposable_virtual_card)

## pending_top_up / top_up_failed

- "I've already topped up, but I cannot see the funds being available. What happened?" (pending_top_up predicted as top_up_failed)
- "I  do not see a top-up processed." (pending_top_up predicted as top_up_failed)
- "top-up is slow to process" (pending_top_up predicted as top_up_failed)

## balance_not_updated_after_bank_transfer / pending_transfer

- "Someone transferred money to me and it doesn't show" (pending_transfer predicted as balance_not_updated_after_bank_transfer)
- "I made an out of country transfer and it hasn't went through yet." (balance_not_updated_after_bank_transfer predicted as pending_transfer)
- "How long until my transfer will be available to me" (balance_not_updated_after_bank_transfer predicted as pending_transfer)

## card_not_working / pin_blocked

- "How do I unblock my card using the app?" (card_not_working predicted as pin_blocked)
- "How do I reset my PIN, I can't seem to use my card?" (pin_blocked predicted as card_not_working)
- "What do I do if the bank machine won't accept my PIN attempts anymore?" (pin_blocked predicted as card_not_working)

## card_payment_wrong_exchange_rate / wrong_exchange_rate_for_cash_withdrawal

- "The exchange rate seems off on this transaction" (card_payment_wrong_exchange_rate predicted as wrong_exchange_rate_for_cash_withdrawal)
- "How can I check the exchange rate applied to my transaction?" (card_payment_wrong_exchange_rate predicted as wrong_exchange_rate_for_cash_withdrawal)
- "Can you look to make sure the exchange rate is correct" (wrong_exchange_rate_for_cash_withdrawal predicted as card_payment_wrong_exchange_rate)
