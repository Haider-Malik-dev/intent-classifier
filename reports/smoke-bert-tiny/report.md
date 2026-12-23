# Test report: smoke-bert-tiny

- Test examples: 3080
- Accuracy: 0.1091
- Macro-F1: 0.0844

## 15 most confused pairs

| True intent | Predicted as | Count |
|---|---|---:|
| top_up_limits | verify_top_up | 26 |
| cash_withdrawal_charge | transfer_fee_charged | 25 |
| verify_source_of_funds | wrong_amount_of_cash_received | 23 |
| get_physical_card | activate_my_card | 22 |
| automatic_top_up | verify_top_up | 22 |
| getting_virtual_card | order_physical_card | 20 |
| declined_transfer | transaction_charged_twice | 20 |
| Refund_not_showing_up | card_linking | 19 |
| change_pin | activate_my_card | 19 |
| transfer_timing | transfer_fee_charged | 18 |
| exchange_rate | exchange_charge | 18 |
| balance_not_updated_after_bank_transfer | transfer_fee_charged | 17 |
| unable_to_verify_identity | activate_my_card | 16 |
| supported_cards_and_currencies | exchange_charge | 16 |
| pin_blocked | activate_my_card | 16 |

## Low-confidence rejection

Confidence is the top softmax probability. Each threshold is the lowest one at which the validation messages kept reach the target accuracy; the test columns apply it unchanged. Coverage is the share of messages kept (the rest go to a person).

| Target accuracy (val) | Threshold | Val coverage | Val accuracy | Test coverage | Test accuracy |
|---|---:|---:|---:|---:|---:|
| none (keep all) | - | 1.000 | 0.130 | 1.000 | 0.109 |
| 0.90 | 0.024 | 0.015 | 1.000 | 0.015 | 0.711 |
| **0.95 (chosen)** | 0.024 | 0.015 | 1.000 | 0.015 | 0.711 |
| 0.97 | 0.024 | 0.015 | 1.000 | 0.015 | 0.711 |
| 0.99 | 0.024 | 0.015 | 1.000 | 0.015 | 0.711 |

## Per-class results (worst F1 first)

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| apple_pay_or_google_pay | 0.000 | 0.000 | 0.000 | 40 |
| atm_support | 0.000 | 0.000 | 0.000 | 40 |
| automatic_top_up | 0.000 | 0.000 | 0.000 | 40 |
| beneficiary_not_allowed | 0.000 | 0.000 | 0.000 | 40 |
| card_acceptance | 0.000 | 0.000 | 0.000 | 40 |
| card_delivery_estimate | 0.000 | 0.000 | 0.000 | 40 |
| card_not_working | 0.000 | 0.000 | 0.000 | 40 |
| card_payment_fee_charged | 0.000 | 0.000 | 0.000 | 40 |
| card_payment_not_recognised | 0.000 | 0.000 | 0.000 | 40 |
| card_swallowed | 0.000 | 0.000 | 0.000 | 40 |
| cash_withdrawal_charge | 0.000 | 0.000 | 0.000 | 40 |
| compromised_card | 0.000 | 0.000 | 0.000 | 40 |
| contactless_not_working | 0.000 | 0.000 | 0.000 | 40 |
| country_support | 0.000 | 0.000 | 0.000 | 40 |
| declined_cash_withdrawal | 0.000 | 0.000 | 0.000 | 40 |
| edit_personal_details | 0.000 | 0.000 | 0.000 | 40 |
| exchange_rate | 0.000 | 0.000 | 0.000 | 40 |
| failed_transfer | 0.000 | 0.000 | 0.000 | 40 |
| get_physical_card | 0.000 | 0.000 | 0.000 | 40 |
| getting_virtual_card | 0.000 | 0.000 | 0.000 | 40 |
| lost_or_stolen_card | 0.000 | 0.000 | 0.000 | 40 |
| pending_card_payment | 0.000 | 0.000 | 0.000 | 40 |
| pending_cash_withdrawal | 0.000 | 0.000 | 0.000 | 40 |
| pending_top_up | 0.000 | 0.000 | 0.000 | 40 |
| receiving_money | 0.000 | 0.000 | 0.000 | 40 |
| Refund_not_showing_up | 0.000 | 0.000 | 0.000 | 40 |
| reverted_card_payment? | 0.000 | 0.000 | 0.000 | 40 |
| terminate_account | 0.000 | 0.000 | 0.000 | 40 |
| top_up_failed | 0.000 | 0.000 | 0.000 | 40 |
| top_up_limits | 0.000 | 0.000 | 0.000 | 40 |
| top_up_reverted | 0.000 | 0.000 | 0.000 | 40 |
| topping_up_by_card | 0.000 | 0.000 | 0.000 | 40 |
| transfer_not_received_by_recipient | 0.000 | 0.000 | 0.000 | 40 |
| transfer_timing | 0.000 | 0.000 | 0.000 | 40 |
| unable_to_verify_identity | 0.000 | 0.000 | 0.000 | 40 |
| verify_my_identity | 0.000 | 0.000 | 0.000 | 40 |
| verify_source_of_funds | 0.000 | 0.000 | 0.000 | 40 |
| virtual_card_not_working | 0.000 | 0.000 | 0.000 | 40 |
| declined_transfer | 0.020 | 0.025 | 0.022 | 40 |
| card_payment_wrong_exchange_rate | 0.021 | 0.025 | 0.023 | 40 |
| pending_transfer | 0.036 | 0.025 | 0.029 | 40 |
| fiat_currency_support | 0.250 | 0.025 | 0.045 | 40 |
| card_linking | 0.031 | 0.100 | 0.047 | 40 |
| balance_not_updated_after_bank_transfer | 0.040 | 0.075 | 0.052 | 40 |
| cash_withdrawal_not_recognised | 0.045 | 0.075 | 0.057 | 40 |
| request_refund | 0.036 | 0.200 | 0.061 | 40 |
| pin_blocked | 0.100 | 0.050 | 0.067 | 40 |
| balance_not_updated_after_cheque_or_cash_deposit | 0.222 | 0.050 | 0.082 | 40 |
| card_arrival | 0.069 | 0.100 | 0.082 | 40 |
| change_pin | 0.222 | 0.050 | 0.082 | 40 |
| supported_cards_and_currencies | 0.222 | 0.050 | 0.082 | 40 |
| wrong_amount_of_cash_received | 0.046 | 0.500 | 0.084 | 40 |
| disposable_card_limits | 0.667 | 0.050 | 0.093 | 40 |
| extra_charge_on_statement | 0.130 | 0.075 | 0.095 | 40 |
| transfer_fee_charged | 0.055 | 0.450 | 0.098 | 40 |
| transaction_charged_twice | 0.064 | 0.275 | 0.104 | 40 |
| why_verify_identity | 0.429 | 0.075 | 0.128 | 40 |
| getting_spare_card | 0.500 | 0.075 | 0.130 | 40 |
| activate_my_card | 0.086 | 0.525 | 0.148 | 40 |
| age_limit | 0.308 | 0.100 | 0.151 | 40 |
| lost_or_stolen_phone | 0.667 | 0.100 | 0.174 | 40 |
| exchange_charge | 0.119 | 0.500 | 0.192 | 40 |
| top_up_by_cash_or_cheque | 0.500 | 0.125 | 0.200 | 40 |
| wrong_exchange_rate_for_cash_withdrawal | 0.146 | 0.325 | 0.202 | 40 |
| transfer_into_account | 0.205 | 0.200 | 0.203 | 40 |
| top_up_by_bank_transfer_charge | 0.167 | 0.300 | 0.214 | 40 |
| exchange_via_app | 0.400 | 0.150 | 0.218 | 40 |
| get_disposable_virtual_card | 1.000 | 0.125 | 0.222 | 40 |
| card_about_to_expire | 0.179 | 0.300 | 0.224 | 40 |
| order_physical_card | 0.204 | 0.250 | 0.225 | 40 |
| cancel_transfer | 0.320 | 0.200 | 0.246 | 40 |
| verify_top_up | 0.155 | 0.900 | 0.265 | 40 |
| declined_card_payment | 0.346 | 0.225 | 0.273 | 40 |
| passcode_forgotten | 1.000 | 0.175 | 0.298 | 40 |
| top_up_by_card_charge | 0.462 | 0.300 | 0.364 | 40 |
| direct_debit_payment_not_recognised | 0.414 | 0.600 | 0.490 | 40 |
| visa_or_mastercard | 0.839 | 0.650 | 0.732 | 40 |
