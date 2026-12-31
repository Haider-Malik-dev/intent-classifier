# Test report: tfidf-wordchar-logreg

- Test examples: 3080
- Accuracy: 0.9088
- Macro-F1: 0.9089

## 15 most confused pairs

| True intent | Predicted as | Count |
|---|---|---:|
| virtual_card_not_working | get_disposable_virtual_card | 5 |
| pending_top_up | top_up_failed | 5 |
| virtual_card_not_working | getting_virtual_card | 4 |
| verify_my_identity | why_verify_identity | 4 |
| top_up_failed | top_up_reverted | 4 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 |
| why_verify_identity | unable_to_verify_identity | 3 |
| unable_to_verify_identity | why_verify_identity | 3 |
| top_up_reverted | top_up_failed | 3 |
| pin_blocked | card_not_working | 3 |
| pending_transfer | failed_transfer | 3 |
| fiat_currency_support | exchange_via_app | 3 |
| disposable_card_limits | getting_virtual_card | 3 |
| disposable_card_limits | get_disposable_virtual_card | 3 |
| card_arrival | card_delivery_estimate | 3 |

## Low-confidence rejection

Confidence is the top softmax probability. Each threshold is the lowest one at which the validation messages kept reach the target accuracy; the test columns apply it unchanged. Coverage is the share of messages kept (the rest go to a person).

| Target accuracy (val) | Threshold | Val coverage | Val accuracy | Test coverage | Test accuracy |
|---|---:|---:|---:|---:|---:|
| none (keep all) | - | 1.000 | 0.899 | 1.000 | 0.909 |
| 0.90 | 0.131 | 0.999 | 0.900 | 1.000 | 0.909 |
| **0.95 (chosen)** | 0.578 | 0.907 | 0.950 | 0.910 | 0.953 |
| 0.97 | 0.776 | 0.827 | 0.971 | 0.839 | 0.973 |
| 0.99 | 0.974 | 0.590 | 0.992 | 0.587 | 0.992 |

## Scores against accuracy

Test messages by their top score. If a score can be read as the chance of being right, the last two columns agree. Average gap, weighted by messages (expected calibration error): 0.010.

| Top score | Messages | Mean score | Accuracy |
|---|---:|---:|---:|
| 0.0 to 0.1 | 1 | 0.086 | 0.000 |
| 0.1 to 0.2 | 11 | 0.178 | 0.182 |
| 0.2 to 0.3 | 33 | 0.250 | 0.333 |
| 0.3 to 0.4 | 70 | 0.352 | 0.357 |
| 0.4 to 0.5 | 75 | 0.460 | 0.493 |
| 0.5 to 0.6 | 110 | 0.548 | 0.627 |
| 0.6 to 0.7 | 108 | 0.651 | 0.704 |
| 0.7 to 0.8 | 132 | 0.754 | 0.750 |
| 0.8 to 0.9 | 234 | 0.856 | 0.889 |
| 0.9 to 1.0 | 2306 | 0.984 | 0.985 |

## Per-class results (worst F1 first)

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| balance_not_updated_after_bank_transfer | 0.769 | 0.750 | 0.759 | 40 |
| top_up_failed | 0.762 | 0.800 | 0.780 | 40 |
| pending_transfer | 0.805 | 0.825 | 0.815 | 40 |
| failed_transfer | 0.791 | 0.850 | 0.819 | 40 |
| virtual_card_not_working | 1.000 | 0.700 | 0.824 | 40 |
| card_not_working | 0.731 | 0.950 | 0.826 | 40 |
| wrong_exchange_rate_for_cash_withdrawal | 0.865 | 0.800 | 0.831 | 40 |
| pending_top_up | 0.846 | 0.825 | 0.835 | 40 |
| pin_blocked | 0.889 | 0.800 | 0.842 | 40 |
| get_disposable_virtual_card | 0.814 | 0.875 | 0.843 | 40 |
| transfer_not_received_by_recipient | 0.814 | 0.875 | 0.843 | 40 |
| why_verify_identity | 0.814 | 0.875 | 0.843 | 40 |
| declined_cash_withdrawal | 0.833 | 0.875 | 0.854 | 40 |
| getting_virtual_card | 0.776 | 0.950 | 0.854 | 40 |
| top_up_reverted | 0.872 | 0.850 | 0.861 | 40 |
| unable_to_verify_identity | 0.872 | 0.850 | 0.861 | 40 |
| verify_my_identity | 0.872 | 0.850 | 0.861 | 40 |
| disposable_card_limits | 0.917 | 0.825 | 0.868 | 40 |
| topping_up_by_card | 0.895 | 0.850 | 0.872 | 40 |
| transfer_timing | 0.895 | 0.850 | 0.872 | 40 |
| declined_transfer | 0.970 | 0.800 | 0.877 | 40 |
| card_payment_not_recognised | 0.857 | 0.900 | 0.878 | 40 |
| reverted_card_payment? | 0.841 | 0.925 | 0.881 | 40 |
| cash_withdrawal_not_recognised | 0.826 | 0.950 | 0.884 | 40 |
| card_delivery_estimate | 0.897 | 0.875 | 0.886 | 40 |
| compromised_card | 0.878 | 0.900 | 0.889 | 40 |
| exchange_via_app | 0.878 | 0.900 | 0.889 | 40 |
| order_physical_card | 0.878 | 0.900 | 0.889 | 40 |
| wrong_amount_of_cash_received | 0.878 | 0.900 | 0.889 | 40 |
| fiat_currency_support | 0.971 | 0.825 | 0.892 | 40 |
| request_refund | 0.844 | 0.950 | 0.894 | 40 |
| extra_charge_on_statement | 0.921 | 0.875 | 0.897 | 40 |
| card_arrival | 0.900 | 0.900 | 0.900 | 40 |
| card_payment_wrong_exchange_rate | 0.900 | 0.900 | 0.900 | 40 |
| exchange_charge | 0.900 | 0.900 | 0.900 | 40 |
| get_physical_card | 0.881 | 0.925 | 0.902 | 40 |
| transfer_into_account | 0.881 | 0.925 | 0.902 | 40 |
| card_acceptance | 0.946 | 0.875 | 0.909 | 40 |
| direct_debit_payment_not_recognised | 0.946 | 0.875 | 0.909 | 40 |
| card_payment_fee_charged | 0.923 | 0.900 | 0.911 | 40 |
| getting_spare_card | 0.923 | 0.900 | 0.911 | 40 |
| lost_or_stolen_card | 0.923 | 0.900 | 0.911 | 40 |
| pending_card_payment | 0.923 | 0.900 | 0.911 | 40 |
| declined_card_payment | 0.884 | 0.950 | 0.916 | 40 |
| pending_cash_withdrawal | 0.925 | 0.925 | 0.925 | 40 |
| supported_cards_and_currencies | 0.870 | 1.000 | 0.930 | 40 |
| atm_support | 0.973 | 0.900 | 0.935 | 40 |
| card_swallowed | 0.973 | 0.900 | 0.935 | 40 |
| top_up_by_bank_transfer_charge | 0.973 | 0.900 | 0.935 | 40 |
| change_pin | 0.949 | 0.925 | 0.937 | 40 |
| exchange_rate | 0.907 | 0.975 | 0.940 | 40 |
| contactless_not_working | 1.000 | 0.900 | 0.947 | 40 |
| cancel_transfer | 0.974 | 0.925 | 0.949 | 40 |
| balance_not_updated_after_cheque_or_cash_deposit | 0.950 | 0.950 | 0.950 | 40 |
| cash_withdrawal_charge | 0.950 | 0.950 | 0.950 | 40 |
| top_up_by_cash_or_cheque | 0.950 | 0.950 | 0.950 | 40 |
| top_up_limits | 0.950 | 0.950 | 0.950 | 40 |
| transfer_fee_charged | 0.950 | 0.950 | 0.950 | 40 |
| top_up_by_card_charge | 0.929 | 0.975 | 0.951 | 40 |
| transaction_charged_twice | 0.909 | 1.000 | 0.952 | 40 |
| automatic_top_up | 1.000 | 0.925 | 0.961 | 40 |
| Refund_not_showing_up | 1.000 | 0.925 | 0.961 | 40 |
| visa_or_mastercard | 1.000 | 0.925 | 0.961 | 40 |
| beneficiary_not_allowed | 0.974 | 0.950 | 0.962 | 40 |
| card_linking | 0.951 | 0.975 | 0.963 | 40 |
| country_support | 0.930 | 1.000 | 0.964 | 40 |
| activate_my_card | 1.000 | 0.950 | 0.974 | 40 |
| card_about_to_expire | 1.000 | 0.950 | 0.974 | 40 |
| receiving_money | 1.000 | 0.950 | 0.974 | 40 |
| verify_source_of_funds | 0.952 | 1.000 | 0.976 | 40 |
| lost_or_stolen_phone | 1.000 | 0.975 | 0.987 | 40 |
| age_limit | 0.976 | 1.000 | 0.988 | 40 |
| edit_personal_details | 0.976 | 1.000 | 0.988 | 40 |
| terminate_account | 0.976 | 1.000 | 0.988 | 40 |
| verify_top_up | 0.976 | 1.000 | 0.988 | 40 |
| apple_pay_or_google_pay | 1.000 | 1.000 | 1.000 | 40 |
| passcode_forgotten | 1.000 | 1.000 | 1.000 | 40 |
