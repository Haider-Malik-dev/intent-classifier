# Test report: tfidf-logreg

- Test examples: 3080
- Accuracy: 0.8886
- Macro-F1: 0.8889

## 15 most confused pairs

| True intent | Predicted as | Count |
|---|---|---:|
| verify_my_identity | why_verify_identity | 7 |
| virtual_card_not_working | getting_virtual_card | 6 |
| unable_to_verify_identity | verify_my_identity | 6 |
| card_acceptance | card_not_working | 6 |
| wrong_exchange_rate_for_cash_withdrawal | card_payment_wrong_exchange_rate | 5 |
| top_up_reverted | top_up_failed | 5 |
| pending_top_up | top_up_failed | 5 |
| transfer_not_received_by_recipient | balance_not_updated_after_bank_transfer | 4 |
| top_up_failed | top_up_reverted | 4 |
| pin_blocked | get_physical_card | 4 |
| pin_blocked | card_not_working | 4 |
| pending_transfer | transfer_not_received_by_recipient | 4 |
| fiat_currency_support | exchange_via_app | 4 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 |
| reverted_card_payment? | declined_card_payment | 3 |

## Low-confidence rejection

Confidence is the top softmax probability. Each threshold is the lowest one at which the validation messages kept reach the target accuracy; the test columns apply it unchanged. Coverage is the share of messages kept (the rest go to a person).

| Target accuracy (val) | Threshold | Val coverage | Val accuracy | Test coverage | Test accuracy |
|---|---:|---:|---:|---:|---:|
| none (keep all) | - | 1.000 | 0.886 | 1.000 | 0.889 |
| 0.90 | 0.166 | 0.983 | 0.900 | 0.989 | 0.897 |
| **0.95 (chosen)** | 0.577 | 0.860 | 0.950 | 0.862 | 0.949 |
| 0.97 | 0.777 | 0.757 | 0.971 | 0.761 | 0.974 |
| 0.99 | 0.946 | 0.551 | 0.991 | 0.549 | 0.992 |

## Scores against accuracy

Test messages by their top score. If a score can be read as the chance of being right, the last two columns agree. Average gap, weighted by messages (expected calibration error): 0.039.

| Top score | Messages | Mean score | Accuracy |
|---|---:|---:|---:|
| 0.0 to 0.1 | 5 | 0.078 | 0.200 |
| 0.1 to 0.2 | 48 | 0.157 | 0.229 |
| 0.2 to 0.3 | 67 | 0.255 | 0.448 |
| 0.3 to 0.4 | 94 | 0.355 | 0.543 |
| 0.4 to 0.5 | 118 | 0.450 | 0.500 |
| 0.5 to 0.6 | 123 | 0.549 | 0.675 |
| 0.6 to 0.7 | 161 | 0.653 | 0.770 |
| 0.7 to 0.8 | 183 | 0.756 | 0.803 |
| 0.8 to 0.9 | 305 | 0.857 | 0.928 |
| 0.9 to 1.0 | 1976 | 0.978 | 0.986 |

## Per-class results (worst F1 first)

| Intent | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| balance_not_updated_after_bank_transfer | 0.667 | 0.750 | 0.706 | 40 |
| pending_transfer | 0.800 | 0.700 | 0.747 | 40 |
| top_up_failed | 0.738 | 0.775 | 0.756 | 40 |
| transfer_not_received_by_recipient | 0.702 | 0.825 | 0.759 | 40 |
| card_not_working | 0.661 | 0.925 | 0.771 | 40 |
| verify_my_identity | 0.795 | 0.775 | 0.785 | 40 |
| wrong_exchange_rate_for_cash_withdrawal | 0.833 | 0.750 | 0.789 | 40 |
| topping_up_by_card | 0.857 | 0.750 | 0.800 | 40 |
| failed_transfer | 0.773 | 0.850 | 0.810 | 40 |
| transfer_timing | 0.821 | 0.800 | 0.810 | 40 |
| card_acceptance | 0.882 | 0.750 | 0.811 | 40 |
| pin_blocked | 0.842 | 0.800 | 0.821 | 40 |
| getting_virtual_card | 0.755 | 0.925 | 0.831 | 40 |
| declined_card_payment | 0.745 | 0.950 | 0.835 | 40 |
| top_up_reverted | 0.846 | 0.825 | 0.835 | 40 |
| fiat_currency_support | 0.912 | 0.775 | 0.838 | 40 |
| unable_to_verify_identity | 0.912 | 0.775 | 0.838 | 40 |
| virtual_card_not_working | 1.000 | 0.725 | 0.841 | 40 |
| compromised_card | 0.889 | 0.800 | 0.842 | 40 |
| pending_top_up | 0.889 | 0.800 | 0.842 | 40 |
| why_verify_identity | 0.800 | 0.900 | 0.847 | 40 |
| extra_charge_on_statement | 0.833 | 0.875 | 0.854 | 40 |
| card_payment_not_recognised | 0.892 | 0.825 | 0.857 | 40 |
| get_disposable_virtual_card | 0.872 | 0.850 | 0.861 | 40 |
| order_physical_card | 0.872 | 0.850 | 0.861 | 40 |
| card_arrival | 0.854 | 0.875 | 0.864 | 40 |
| declined_cash_withdrawal | 0.837 | 0.900 | 0.867 | 40 |
| get_physical_card | 0.837 | 0.900 | 0.867 | 40 |
| reverted_card_payment? | 0.837 | 0.900 | 0.867 | 40 |
| atm_support | 0.895 | 0.850 | 0.872 | 40 |
| direct_debit_payment_not_recognised | 0.895 | 0.850 | 0.872 | 40 |
| exchange_charge | 0.895 | 0.850 | 0.872 | 40 |
| card_payment_wrong_exchange_rate | 0.857 | 0.900 | 0.878 | 40 |
| exchange_via_app | 0.857 | 0.900 | 0.878 | 40 |
| cash_withdrawal_not_recognised | 0.841 | 0.925 | 0.881 | 40 |
| top_up_by_cash_or_cheque | 0.919 | 0.850 | 0.883 | 40 |
| supported_cards_and_currencies | 0.826 | 0.950 | 0.884 | 40 |
| card_delivery_estimate | 0.897 | 0.875 | 0.886 | 40 |
| top_up_by_bank_transfer_charge | 0.897 | 0.875 | 0.886 | 40 |
| pending_card_payment | 0.878 | 0.900 | 0.889 | 40 |
| transfer_into_account | 0.860 | 0.925 | 0.892 | 40 |
| disposable_card_limits | 0.944 | 0.850 | 0.895 | 40 |
| pending_cash_withdrawal | 0.921 | 0.875 | 0.897 | 40 |
| contactless_not_working | 1.000 | 0.825 | 0.904 | 40 |
| declined_transfer | 0.971 | 0.850 | 0.907 | 40 |
| wrong_amount_of_cash_received | 0.923 | 0.900 | 0.911 | 40 |
| getting_spare_card | 0.902 | 0.925 | 0.914 | 40 |
| lost_or_stolen_card | 0.884 | 0.950 | 0.916 | 40 |
| card_swallowed | 1.000 | 0.850 | 0.919 | 40 |
| card_payment_fee_charged | 0.947 | 0.900 | 0.923 | 40 |
| balance_not_updated_after_cheque_or_cash_deposit | 0.925 | 0.925 | 0.925 | 40 |
| request_refund | 0.925 | 0.925 | 0.925 | 40 |
| country_support | 0.905 | 0.950 | 0.927 | 40 |
| exchange_rate | 0.886 | 0.975 | 0.929 | 40 |
| change_pin | 0.973 | 0.900 | 0.935 | 40 |
| cancel_transfer | 0.949 | 0.925 | 0.937 | 40 |
| cash_withdrawal_charge | 0.949 | 0.925 | 0.937 | 40 |
| activate_my_card | 0.927 | 0.950 | 0.938 | 40 |
| transfer_fee_charged | 0.927 | 0.950 | 0.938 | 40 |
| Refund_not_showing_up | 0.974 | 0.925 | 0.949 | 40 |
| beneficiary_not_allowed | 0.950 | 0.950 | 0.950 | 40 |
| card_linking | 0.950 | 0.950 | 0.950 | 40 |
| top_up_by_card_charge | 0.929 | 0.975 | 0.951 | 40 |
| top_up_limits | 0.929 | 0.975 | 0.951 | 40 |
| transaction_charged_twice | 0.909 | 1.000 | 0.952 | 40 |
| automatic_top_up | 1.000 | 0.925 | 0.961 | 40 |
| visa_or_mastercard | 1.000 | 0.925 | 0.961 | 40 |
| card_about_to_expire | 0.951 | 0.975 | 0.963 | 40 |
| receiving_money | 1.000 | 0.950 | 0.974 | 40 |
| terminate_account | 0.952 | 1.000 | 0.976 | 40 |
| verify_source_of_funds | 0.952 | 1.000 | 0.976 | 40 |
| lost_or_stolen_phone | 1.000 | 0.975 | 0.987 | 40 |
| edit_personal_details | 0.976 | 1.000 | 0.988 | 40 |
| age_limit | 1.000 | 1.000 | 1.000 | 40 |
| apple_pay_or_google_pay | 1.000 | 1.000 | 1.000 | 40 |
| passcode_forgotten | 1.000 | 1.000 | 1.000 | 40 |
| verify_top_up | 1.000 | 1.000 | 1.000 | 40 |
