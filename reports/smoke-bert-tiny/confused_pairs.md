# Most confused intent pairs: smoke-bert-tiny

Test-set errors between two intents, counting both directions. Up to three misclassified test messages are shown per pair.

| Intent A | Intent B | A predicted as B | B predicted as A | Total |
|---|---|---:|---:|---:|
| top_up_limits | verify_top_up | 26 | 0 | 26 |
| cash_withdrawal_charge | transfer_fee_charged | 25 | 0 | 25 |
| verify_source_of_funds | wrong_amount_of_cash_received | 23 | 0 | 23 |
| activate_my_card | get_physical_card | 0 | 22 | 22 |
| automatic_top_up | verify_top_up | 22 | 0 | 22 |
| declined_transfer | transaction_charged_twice | 20 | 0 | 20 |
| getting_virtual_card | order_physical_card | 20 | 0 | 20 |
| activate_my_card | change_pin | 0 | 19 | 19 |
| card_linking | Refund_not_showing_up | 0 | 19 | 19 |
| exchange_charge | exchange_rate | 0 | 18 | 18 |

## top_up_limits / verify_top_up

- "can you limit my top up?" (top_up_limits predicted as verify_top_up)
- "Am I free to top-up as much as I want?" (top_up_limits predicted as verify_top_up)
- "Is there a top up limit for my account?" (top_up_limits predicted as verify_top_up)

## cash_withdrawal_charge / transfer_fee_charged

- "Why am I being charged when I withdraw cash?" (cash_withdrawal_charge predicted as transfer_fee_charged)
- "What is this charge on my account for a cash withdrawl?" (cash_withdrawal_charge predicted as transfer_fee_charged)
- "How come you charge for cash withdrawals? I withdrew cash after buying groceries today, and there seems to be a new fee" (cash_withdrawal_charge predicted as transfer_fee_charged)

## verify_source_of_funds / wrong_amount_of_cash_received

- "Can I verify the source of my funds?" (verify_source_of_funds predicted as wrong_amount_of_cash_received)
- "I want information about the source of funds." (verify_source_of_funds predicted as wrong_amount_of_cash_received)
- "I would like to verify the source of my money" (verify_source_of_funds predicted as wrong_amount_of_cash_received)

## activate_my_card / get_physical_card

- "What do I do with my card PIN?" (get_physical_card predicted as activate_my_card)
- "I do not have my pin" (get_physical_card predicted as activate_my_card)
- "How do I set-up my PIN for the new card?" (get_physical_card predicted as activate_my_card)

## automatic_top_up / verify_top_up

- "Is there a limit when using auto top-up?" (automatic_top_up predicted as verify_top_up)
- "How do I use auto top up?" (automatic_top_up predicted as verify_top_up)
- "If there isn't much money left can it automatically top-up?" (automatic_top_up predicted as verify_top_up)

## declined_transfer / transaction_charged_twice

- "I tried to make a transfer and it was declined. Why?" (declined_transfer predicted as transaction_charged_twice)
- "Good morning. I tried to make a purchase with my credit card last night and again this morning. Both times it was declined. Can you investigate?" (declined_transfer predicted as transaction_charged_twice)
- "why was my transfer declined" (declined_transfer predicted as transaction_charged_twice)

## getting_virtual_card / order_physical_card

- "How do you get a virtual card?" (getting_virtual_card predicted as order_physical_card)
- "Where can I find a virtual card?" (getting_virtual_card predicted as order_physical_card)
- "Is there an option to have a virtual card?" (getting_virtual_card predicted as order_physical_card)

## activate_my_card / change_pin

- "Where do I change my PIN?" (change_pin predicted as activate_my_card)
- "If I am overseas, how do I change my pin?" (change_pin predicted as activate_my_card)
- "How might  I change my PIN?" (change_pin predicted as activate_my_card)

## card_linking / Refund_not_showing_up

- "My refund is missing from my statement." (Refund_not_showing_up predicted as card_linking)
- "I requested a refund, and never received it. What can I do?" (Refund_not_showing_up predicted as card_linking)
- "There's a refund missing from my statement" (Refund_not_showing_up predicted as card_linking)

## exchange_charge / exchange_rate

- "I need to know your exchange rates." (exchange_rate predicted as exchange_charge)
- "How did you come up with your exchange rates?" (exchange_rate predicted as exchange_charge)
- "Where do you guys acquire your exchange rate?" (exchange_rate predicted as exchange_charge)
