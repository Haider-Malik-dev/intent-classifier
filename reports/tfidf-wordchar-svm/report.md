# Test report: tfidf-wordchar-svm

- Test examples: 3080
- Accuracy: 0.9117
- Macro-F1: 0.9118

## 15 most confused pairs

| True intent | Predicted as | Count |
|---|---|---:|
| verify_my_identity | why_verify_identity | 5 |
| top_up_failed | top_up_reverted | 4 |
| pending_top_up | top_up_failed | 4 |
| card_arrival | card_delivery_estimate | 4 |
| why_verify_identity | unable_to_verify_identity | 3 |
| unable_to_verify_identity | verify_my_identity | 3 |
| top_up_reverted | top_up_failed | 3 |
| pin_blocked | card_not_working | 3 |
| pending_transfer | transfer_not_received_by_recipient | 3 |
| fiat_currency_support | exchange_via_app | 3 |
| disposable_card_limits | getting_virtual_card | 3 |
| disposable_card_limits | get_disposable_virtual_card | 3 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 3 |
| balance_not_updated_after_bank_transfer | pending_transfer | 3 |
| wrong_exchange_rate_for_cash_withdrawal | card_payment_wrong_exchange_rate | 2 |

## Low-confidence rejection

Confidence is the top decision-function value. Each threshold is the lowest one at which the validation messages kept reach the target accuracy; the test columns apply it unchanged. Coverage is the share of messages kept (the rest go to a person).

| Target accuracy (val) | Threshold | Val coverage | Val accuracy | Test coverage | Test accuracy |
|---|---:|---:|---:|---:|---:|
| none (keep all) | - | 1.000 | 0.898 | 1.000 | 0.912 |
| 0.90 | -0.781 | 0.997 | 0.901 | 0.998 | 0.913 |
| **0.95 (chosen)** | -0.028 | 0.851 | 0.951 | 0.856 | 0.959 |
| 0.97 | 0.127 | 0.785 | 0.971 | 0.796 | 0.972 |
| 0.99 | 0.481 | 0.603 | 0.990 | 0.609 | 0.989 |

## Per-class results (worst F1 first)

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| balance_not_updated_after_bank_transfer | 0.775 | 0.775 | 0.775 | 40 |
| pending_transfer | 0.795 | 0.775 | 0.785 | 40 |
| top_up_failed | 0.795 | 0.775 | 0.785 | 40 |
| failed_transfer | 0.767 | 0.825 | 0.795 | 40 |
| card_not_working | 0.735 | 0.900 | 0.809 | 40 |
| verify_my_identity | 0.850 | 0.850 | 0.850 | 40 |
| wrong_exchange_rate_for_cash_withdrawal | 0.850 | 0.850 | 0.850 | 40 |
| card_delivery_estimate | 0.833 | 0.875 | 0.854 | 40 |
| transfer_not_received_by_recipient | 0.833 | 0.875 | 0.854 | 40 |
| why_verify_identity | 0.833 | 0.875 | 0.854 | 40 |
| top_up_reverted | 0.892 | 0.825 | 0.857 | 40 |
| card_arrival | 0.872 | 0.850 | 0.861 | 40 |
| transfer_into_account | 0.854 | 0.875 | 0.864 | 40 |
| disposable_card_limits | 0.917 | 0.825 | 0.868 | 40 |
| pin_blocked | 0.917 | 0.825 | 0.868 | 40 |
| unable_to_verify_identity | 0.895 | 0.850 | 0.872 | 40 |
| getting_virtual_card | 0.809 | 0.950 | 0.874 | 40 |
| order_physical_card | 0.875 | 0.875 | 0.875 | 40 |
| fiat_currency_support | 0.970 | 0.800 | 0.877 | 40 |
| exchange_via_app | 0.857 | 0.900 | 0.878 | 40 |
| transfer_timing | 0.919 | 0.850 | 0.883 | 40 |
| card_payment_not_recognised | 0.897 | 0.875 | 0.886 | 40 |
| compromised_card | 0.897 | 0.875 | 0.886 | 40 |
| direct_debit_payment_not_recognised | 0.897 | 0.875 | 0.886 | 40 |
| exchange_charge | 0.897 | 0.875 | 0.886 | 40 |
| get_disposable_virtual_card | 0.897 | 0.875 | 0.886 | 40 |
| pending_card_payment | 0.897 | 0.875 | 0.886 | 40 |
| pending_top_up | 0.878 | 0.900 | 0.889 | 40 |
| card_payment_wrong_exchange_rate | 0.860 | 0.925 | 0.892 | 40 |
| declined_transfer | 0.971 | 0.825 | 0.892 | 40 |
| lost_or_stolen_card | 0.844 | 0.950 | 0.894 | 40 |
| card_acceptance | 0.944 | 0.850 | 0.895 | 40 |
| topping_up_by_card | 0.921 | 0.875 | 0.897 | 40 |
| declined_cash_withdrawal | 0.900 | 0.900 | 0.900 | 40 |
| virtual_card_not_working | 1.000 | 0.825 | 0.904 | 40 |
| cash_withdrawal_not_recognised | 0.864 | 0.950 | 0.905 | 40 |
| declined_card_payment | 0.864 | 0.950 | 0.905 | 40 |
| wrong_amount_of_cash_received | 0.923 | 0.900 | 0.911 | 40 |
| reverted_card_payment? | 0.884 | 0.950 | 0.916 | 40 |
| get_physical_card | 0.867 | 0.975 | 0.918 | 40 |
| supported_cards_and_currencies | 0.851 | 1.000 | 0.920 | 40 |
| card_swallowed | 0.972 | 0.875 | 0.921 | 40 |
| card_payment_fee_charged | 0.947 | 0.900 | 0.923 | 40 |
| top_up_by_cash_or_cheque | 0.947 | 0.900 | 0.923 | 40 |
| getting_spare_card | 0.925 | 0.925 | 0.925 | 40 |
| exchange_rate | 0.905 | 0.950 | 0.927 | 40 |
| top_up_limits | 0.905 | 0.950 | 0.927 | 40 |
| beneficiary_not_allowed | 0.949 | 0.925 | 0.937 | 40 |
| cash_withdrawal_charge | 0.949 | 0.925 | 0.937 | 40 |
| extra_charge_on_statement | 0.949 | 0.925 | 0.937 | 40 |
| pending_cash_withdrawal | 0.949 | 0.925 | 0.937 | 40 |
| transfer_fee_charged | 0.949 | 0.925 | 0.937 | 40 |
| request_refund | 0.927 | 0.950 | 0.938 | 40 |
| transaction_charged_twice | 0.889 | 1.000 | 0.941 | 40 |
| top_up_by_bank_transfer_charge | 1.000 | 0.900 | 0.947 | 40 |
| Refund_not_showing_up | 0.974 | 0.925 | 0.949 | 40 |
| atm_support | 0.929 | 0.975 | 0.951 | 40 |
| country_support | 0.929 | 0.975 | 0.951 | 40 |
| top_up_by_card_charge | 0.929 | 0.975 | 0.951 | 40 |
| change_pin | 1.000 | 0.925 | 0.961 | 40 |
| contactless_not_working | 1.000 | 0.925 | 0.961 | 40 |
| visa_or_mastercard | 1.000 | 0.925 | 0.961 | 40 |
| balance_not_updated_after_cheque_or_cash_deposit | 0.974 | 0.950 | 0.962 | 40 |
| cancel_transfer | 0.974 | 0.950 | 0.962 | 40 |
| card_linking | 0.951 | 0.975 | 0.963 | 40 |
| verify_source_of_funds | 0.930 | 1.000 | 0.964 | 40 |
| age_limit | 0.952 | 1.000 | 0.976 | 40 |
| edit_personal_details | 0.952 | 1.000 | 0.976 | 40 |
| activate_my_card | 1.000 | 0.975 | 0.987 | 40 |
| card_about_to_expire | 1.000 | 0.975 | 0.987 | 40 |
| lost_or_stolen_phone | 1.000 | 0.975 | 0.987 | 40 |
| receiving_money | 1.000 | 0.975 | 0.987 | 40 |
| automatic_top_up | 0.976 | 1.000 | 0.988 | 40 |
| passcode_forgotten | 0.976 | 1.000 | 0.988 | 40 |
| apple_pay_or_google_pay | 1.000 | 1.000 | 1.000 | 40 |
| terminate_account | 1.000 | 1.000 | 1.000 | 40 |
| verify_top_up | 1.000 | 1.000 | 1.000 | 40 |
