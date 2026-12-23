# Test report: bert-tiny-banking77

- Test examples: 3080
- Accuracy: 0.9026
- Macro-F1: 0.9025

## 15 most confused pairs

| True intent | Predicted as | Count |
|---|---|---:|
| fiat_currency_support | exchange_via_app | 9 |
| verify_my_identity | why_verify_identity | 8 |
| why_verify_identity | verify_my_identity | 6 |
| top_up_failed | top_up_reverted | 6 |
| unable_to_verify_identity | why_verify_identity | 4 |
| compromised_card | lost_or_stolen_card | 4 |
| balance_not_updated_after_bank_transfer | transfer_timing | 4 |
| wrong_amount_of_cash_received | declined_cash_withdrawal | 3 |
| why_verify_identity | unable_to_verify_identity | 3 |
| virtual_card_not_working | get_disposable_virtual_card | 3 |
| transfer_timing | balance_not_updated_after_bank_transfer | 3 |
| transfer_not_received_by_recipient | balance_not_updated_after_bank_transfer | 3 |
| transfer_into_account | topping_up_by_card | 3 |
| reverted_card_payment? | declined_card_payment | 3 |
| pending_transfer | transfer_timing | 3 |

## Low-confidence rejection

Confidence is the top softmax probability. Each threshold is the lowest one at which the validation messages kept reach the target accuracy; the test columns apply it unchanged. Coverage is the share of messages kept (the rest go to a person).

| Target accuracy (val) | Threshold | Val coverage | Val accuracy | Test coverage | Test accuracy |
|---|---:|---:|---:|---:|---:|
| none (keep all) | - | 1.000 | 0.900 | 1.000 | 0.903 |
| 0.90 | 0.207 | 1.000 | 0.900 | 1.000 | 0.903 |
| **0.95 (chosen)** | 0.867 | 0.895 | 0.951 | 0.888 | 0.951 |
| 0.97 | 0.975 | 0.782 | 0.971 | 0.782 | 0.976 |
| 0.99 | 0.993 | 0.589 | 0.992 | 0.548 | 0.990 |

## Per-class results (worst F1 first)

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| why_verify_identity | 0.698 | 0.750 | 0.723 | 40 |
| balance_not_updated_after_bank_transfer | 0.738 | 0.775 | 0.756 | 40 |
| transfer_not_received_by_recipient | 0.744 | 0.800 | 0.771 | 40 |
| topping_up_by_card | 0.795 | 0.775 | 0.785 | 40 |
| verify_my_identity | 0.795 | 0.775 | 0.785 | 40 |
| card_payment_not_recognised | 0.833 | 0.750 | 0.789 | 40 |
| transfer_into_account | 0.786 | 0.825 | 0.805 | 40 |
| pending_transfer | 0.838 | 0.775 | 0.805 | 40 |
| failed_transfer | 0.773 | 0.850 | 0.810 | 40 |
| fiat_currency_support | 0.966 | 0.700 | 0.812 | 40 |
| declined_transfer | 0.842 | 0.800 | 0.821 | 40 |
| lost_or_stolen_card | 0.842 | 0.800 | 0.821 | 40 |
| top_up_failed | 0.909 | 0.750 | 0.822 | 40 |
| get_disposable_virtual_card | 0.865 | 0.800 | 0.831 | 40 |
| transfer_timing | 0.800 | 0.900 | 0.847 | 40 |
| exchange_via_app | 0.750 | 0.975 | 0.848 | 40 |
| top_up_reverted | 0.850 | 0.850 | 0.850 | 40 |
| compromised_card | 0.892 | 0.825 | 0.857 | 40 |
| declined_card_payment | 0.818 | 0.900 | 0.857 | 40 |
| unable_to_verify_identity | 0.892 | 0.825 | 0.857 | 40 |
| direct_debit_payment_not_recognised | 0.854 | 0.875 | 0.864 | 40 |
| pending_card_payment | 0.917 | 0.825 | 0.868 | 40 |
| virtual_card_not_working | 0.970 | 0.800 | 0.877 | 40 |
| card_payment_fee_charged | 0.857 | 0.900 | 0.878 | 40 |
| disposable_card_limits | 0.878 | 0.900 | 0.889 | 40 |
| card_delivery_estimate | 0.860 | 0.925 | 0.892 | 40 |
| card_not_working | 0.860 | 0.925 | 0.892 | 40 |
| cash_withdrawal_not_recognised | 0.860 | 0.925 | 0.892 | 40 |
| transfer_fee_charged | 0.860 | 0.925 | 0.892 | 40 |
| card_acceptance | 0.944 | 0.850 | 0.895 | 40 |
| beneficiary_not_allowed | 0.921 | 0.875 | 0.897 | 40 |
| top_up_by_bank_transfer_charge | 0.921 | 0.875 | 0.897 | 40 |
| getting_spare_card | 0.900 | 0.900 | 0.900 | 40 |
| pending_top_up | 0.900 | 0.900 | 0.900 | 40 |
| reverted_card_payment? | 0.900 | 0.900 | 0.900 | 40 |
| card_arrival | 0.881 | 0.925 | 0.902 | 40 |
| order_physical_card | 0.881 | 0.925 | 0.902 | 40 |
| supported_cards_and_currencies | 0.864 | 0.950 | 0.905 | 40 |
| exchange_charge | 0.946 | 0.875 | 0.909 | 40 |
| top_up_by_cash_or_cheque | 0.946 | 0.875 | 0.909 | 40 |
| wrong_amount_of_cash_received | 0.946 | 0.875 | 0.909 | 40 |
| card_payment_wrong_exchange_rate | 0.884 | 0.950 | 0.916 | 40 |
| declined_cash_withdrawal | 0.884 | 0.950 | 0.916 | 40 |
| getting_virtual_card | 0.867 | 0.975 | 0.918 | 40 |
| transaction_charged_twice | 0.867 | 0.975 | 0.918 | 40 |
| pin_blocked | 0.972 | 0.875 | 0.921 | 40 |
| receiving_money | 0.925 | 0.925 | 0.925 | 40 |
| wrong_exchange_rate_for_cash_withdrawal | 0.925 | 0.925 | 0.925 | 40 |
| cancel_transfer | 0.973 | 0.900 | 0.935 | 40 |
| pending_cash_withdrawal | 0.927 | 0.950 | 0.938 | 40 |
| request_refund | 0.927 | 0.950 | 0.938 | 40 |
| automatic_top_up | 0.974 | 0.925 | 0.949 | 40 |
| Refund_not_showing_up | 0.974 | 0.925 | 0.949 | 40 |
| balance_not_updated_after_cheque_or_cash_deposit | 0.950 | 0.950 | 0.950 | 40 |
| top_up_by_card_charge | 0.950 | 0.950 | 0.950 | 40 |
| exchange_rate | 0.929 | 0.975 | 0.951 | 40 |
| atm_support | 0.909 | 1.000 | 0.952 | 40 |
| card_swallowed | 1.000 | 0.925 | 0.961 | 40 |
| contactless_not_working | 1.000 | 0.925 | 0.961 | 40 |
| extra_charge_on_statement | 1.000 | 0.925 | 0.961 | 40 |
| visa_or_mastercard | 1.000 | 0.925 | 0.961 | 40 |
| terminate_account | 0.974 | 0.950 | 0.962 | 40 |
| age_limit | 0.951 | 0.975 | 0.963 | 40 |
| card_linking | 0.930 | 1.000 | 0.964 | 40 |
| top_up_limits | 0.930 | 1.000 | 0.964 | 40 |
| cash_withdrawal_charge | 1.000 | 0.950 | 0.974 | 40 |
| activate_my_card | 0.975 | 0.975 | 0.975 | 40 |
| card_about_to_expire | 0.975 | 0.975 | 0.975 | 40 |
| change_pin | 0.952 | 1.000 | 0.976 | 40 |
| get_physical_card | 0.952 | 1.000 | 0.976 | 40 |
| lost_or_stolen_phone | 1.000 | 0.975 | 0.987 | 40 |
| verify_source_of_funds | 1.000 | 0.975 | 0.987 | 40 |
| country_support | 0.976 | 1.000 | 0.988 | 40 |
| edit_personal_details | 0.976 | 1.000 | 0.988 | 40 |
| apple_pay_or_google_pay | 1.000 | 1.000 | 1.000 | 40 |
| passcode_forgotten | 1.000 | 1.000 | 1.000 | 40 |
| verify_top_up | 1.000 | 1.000 | 1.000 | 40 |
