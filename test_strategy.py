from strategy import (
    find_q3_signal,
    evaluate_q4_market
)


# Example:
# Home team leads 84-72 after Q3
home_q3 = 84
away_q3 = 72

signal = find_q3_signal(
    home_q3,
    away_q3
)

print("Q3 SIGNAL")
print("=" * 40)

if signal:
    print(f"Momentum team: {signal['team']}")
    print(f"Q3 margin: +{signal['q3_margin']}")
    print(f"BET AGAINST: {signal['team']}")
else:
    print("No signal")


# Suppose the opponent is +3.5 at -110
odds = -110

result = evaluate_q4_market(odds)

print("\nMARKET")
print("=" * 40)

print(
    f"Model probability: "
    f"{result['model_probability'] * 100:.2f}%"
)

print(
    f"Break-even probability: "
    f"{result['break_even_probability'] * 100:.2f}%"
)

print(
    f"Edge: "
    f"{result['edge'] * 100:.2f}%"
)

print(
    f"Expected value per $1: "
    f"{result['expected_value']:.4f}"
)