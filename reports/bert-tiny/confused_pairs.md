# Most confused intent pairs: bert-tiny-banking77

Test-set errors between two intents, counting both directions. Up to three misclassified test messages are shown per pair.

| Intent A | Intent B | A predicted as B | B predicted as A | Total |
|---|---|---:|---:|---:|
| verify_my_identity | why_verify_identity | 8 | 6 | 14 |
| exchange_via_app | fiat_currency_support | 1 | 9 | 10 |
| balance_not_updated_after_bank_transfer | transfer_timing | 4 | 3 | 7 |
| top_up_failed | top_up_reverted | 6 | 1 | 7 |
| unable_to_verify_identity | why_verify_identity | 4 | 3 | 7 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 3 | 3 | 6 |
| card_arrival | card_delivery_estimate | 3 | 3 | 6 |
| balance_not_updated_after_bank_transfer | pending_transfer | 2 | 3 | 5 |
| compromised_card | lost_or_stolen_card | 4 | 1 | 5 |
| disposable_card_limits | get_disposable_virtual_card | 2 | 3 | 5 |

## verify_my_identity / why_verify_identity

- "What is the need to verify my identity?" (why_verify_identity predicted as verify_my_identity)
- "I would like to not have to do the identity verification." (why_verify_identity predicted as verify_my_identity)
- "I don't like that I have to fill out so much information about my identity." (why_verify_identity predicted as verify_my_identity)

## exchange_via_app / fiat_currency_support

- "What currencies do you do exchanges for?" (fiat_currency_support predicted as exchange_via_app)
- "How do I change currencies to euros?" (fiat_currency_support predicted as exchange_via_app)
- "Can you tell me what currency I can have?" (fiat_currency_support predicted as exchange_via_app)

## balance_not_updated_after_bank_transfer / transfer_timing

- "how long dies it take for transfers to reflect on my balance" (transfer_timing predicted as balance_not_updated_after_bank_transfer)
- "When does the money get transferred to my account" (transfer_timing predicted as balance_not_updated_after_bank_transfer)
- "How long does it take for a transfer?" (transfer_timing predicted as balance_not_updated_after_bank_transfer)

## top_up_failed / top_up_reverted

- "The app wouldn't accept my top up." (top_up_reverted predicted as top_up_failed)
- "I have a top up that didn't go through.  Why?" (top_up_failed predicted as top_up_reverted)
- "Why didn`t my topup go through?" (top_up_failed predicted as top_up_reverted)

## unable_to_verify_identity / why_verify_identity

- "I'd rather not verify my identity." (why_verify_identity predicted as unable_to_verify_identity)
- "I won't verify my identity." (why_verify_identity predicted as unable_to_verify_identity)
- "I do not wish to verify my identity." (why_verify_identity predicted as unable_to_verify_identity)

## balance_not_updated_after_bank_transfer / transfer_not_received_by_recipient

- "how long do money transfers take?" (transfer_not_received_by_recipient predicted as balance_not_updated_after_bank_transfer)
- "The receipient doesn't see my money transfer." (transfer_not_received_by_recipient predicted as balance_not_updated_after_bank_transfer)
- "When will my funds transfer?" (transfer_not_received_by_recipient predicted as balance_not_updated_after_bank_transfer)

## card_arrival / card_delivery_estimate

- "When will I get my card?" (card_arrival predicted as card_delivery_estimate)
- "How long does a card delivery take?" (card_arrival predicted as card_delivery_estimate)
- "How do I know when my card will arrive?" (card_arrival predicted as card_delivery_estimate)

## balance_not_updated_after_bank_transfer / pending_transfer

- "I transferred money yesterday, but it still isn't available?" (pending_transfer predicted as balance_not_updated_after_bank_transfer)
- "Someone transferred money to me and it doesn't show" (pending_transfer predicted as balance_not_updated_after_bank_transfer)
- "Why is a money transfer not showing?" (pending_transfer predicted as balance_not_updated_after_bank_transfer)

## compromised_card / lost_or_stolen_card

- "I believe my card has been stolen, what can I do about this situation? It's urgent." (lost_or_stolen_card predicted as compromised_card)
- "Can I freeze my card right now?" (compromised_card predicted as lost_or_stolen_card)
- "Someone has my card number, freeze my account." (compromised_card predicted as lost_or_stolen_card)

## disposable_card_limits / get_disposable_virtual_card

- "Do these virtual cards have any caps on using them?" (disposable_card_limits predicted as get_disposable_virtual_card)
- "What can I use a virtual disposable card for?" (disposable_card_limits predicted as get_disposable_virtual_card)
- "where do I request a disposable virtual card?" (get_disposable_virtual_card predicted as disposable_card_limits)
