#!/usr/bin/env python3
"""
Standalone test for column mappings without external dependencies
"""
import re
from typing import Dict, Any, Set


# Define the master column mapping
COLUMN_SYNONYMS = {
    # Open synonyms -> O
    'open': 'O',
    'o': 'O',
    
    # High synonyms -> H  
    'high': 'H',
    'h': 'H',
    
    # Low synonyms -> L
    'low': 'L',
    'l': 'L',
    
    # Close synonyms -> C
    'close': 'C',
    'c': 'C',
    
    # Volume synonyms -> V
    'volume': 'V',
    'v': 'V',
    'vol': 'V',
}

# Reverse mapping for adding synonym columns to DataFrames
STANDARD_TO_SYNONYMS = {
    'O': ['open', 'Open', 'OPEN'],
    'H': ['high', 'High', 'HIGH'], 
    'L': ['low', 'Low', 'LOW'],
    'C': ['close', 'Close', 'CLOSE'],
    'V': ['volume', 'Volume', 'VOLUME', 'vol', 'Vol', 'VOL']
}


def normalize_column_name(column_name: str) -> str:
    """Normalize a column name to the standard internal format"""
    lower_name = column_name.lower()
    return COLUMN_SYNONYMS.get(lower_name, column_name)


def normalize_expression(expression: str) -> str:
    """Normalize an expression by converting all OHLCV column references to standard format"""
    if not expression:
        return expression
        
    # Create a working copy
    normalized = expression
    
    # Pattern to match potential column names (word boundaries, optionally followed by [N])
    # This matches: Open, Open[1], CLOSE, close[2], etc.
    column_pattern = r'\b([a-zA-Z][a-zA-Z]*)\b(\[\d+\])?'
    
    def replace_column(match):
        column_name = match.group(1)  # e.g., 'Open'
        array_notation = match.group(2) or ''  # e.g., '[1]' or empty
        
        normalized_name = normalize_column_name(column_name)
        return normalized_name + array_notation
    
    # Apply the replacement
    normalized = re.sub(column_pattern, replace_column, normalized)
    
    return normalized


def create_context_with_synonyms(base_context: Dict[str, Any]) -> Dict[str, Any]:
    """Create an evaluation context with column synonyms added"""
    enhanced_context = base_context.copy()
    
    # Add synonyms for standard OHLCV columns
    for standard_col, synonyms in STANDARD_TO_SYNONYMS.items():
        if standard_col in base_context:
            value = base_context[standard_col]
            for synonym in synonyms:
                enhanced_context[synonym] = value
    
    # Also handle shifted columns (e.g., O_1, C_2)
    for key, value in base_context.items():
        if '_' in key:
            # Check if this is a shifted OHLCV column (e.g., 'O_1', 'C_2')
            parts = key.split('_')
            if len(parts) == 2 and parts[0] in STANDARD_TO_SYNONYMS:
                standard_col, shift = parts[0], parts[1]
                # Add synonyms for shifted columns
                for synonym in STANDARD_TO_SYNONYMS[standard_col]:
                    enhanced_context[f'{synonym}_{shift}'] = value
    
    return enhanced_context


def run_tests():
    """Run all tests"""
    print("Testing column mapping functionality...\n")
    
    # Test 1: Column name normalization
    print("1. Testing column name normalization...")
    assert normalize_column_name('O') == 'O'
    assert normalize_column_name('open') == 'O'
    assert normalize_column_name('Open') == 'O'
    assert normalize_column_name('OPEN') == 'O'
    assert normalize_column_name('close') == 'C'
    assert normalize_column_name('HIGH') == 'H'
    assert normalize_column_name('volume') == 'V'
    assert normalize_column_name('vol') == 'V'
    assert normalize_column_name('ma_20') == 'ma_20'  # Non-OHLCV unchanged
    print("✓ Column name normalization tests passed")
    
    # Test 2: Expression normalization
    print("\n2. Testing expression normalization...")
    assert normalize_expression('Open > Close') == 'O > C'
    assert normalize_expression('HIGH < LOW') == 'H < L'
    assert normalize_expression('volume > 1000') == 'V > 1000'
    assert normalize_expression('Close[1] > Open') == 'C[1] > O'
    assert normalize_expression('Open > close[1] & HIGH > low') == 'O > C[1] & H > L'
    print("✓ Expression normalization tests passed")
    
    # Test 3: Context with synonyms
    print("\n3. Testing context with synonyms...")
    base_context = {'O': 100.0, 'C': 105.0, 'V': 50000}
    enhanced = create_context_with_synonyms(base_context)
    
    # Should have original values
    assert enhanced['O'] == 100.0
    assert enhanced['C'] == 105.0
    assert enhanced['V'] == 50000
    
    # Should have synonyms
    assert enhanced['open'] == 100.0
    assert enhanced['Open'] == 100.0
    assert enhanced['OPEN'] == 100.0
    assert enhanced['close'] == 105.0
    assert enhanced['Close'] == 105.0
    assert enhanced['volume'] == 50000
    print("✓ Context with synonyms tests passed")
    
    # Test 4: Shifted columns
    print("\n4. Testing shifted columns...")
    base_context = {'O_1': 99.0, 'C_2': 103.0}
    enhanced = create_context_with_synonyms(base_context)
    
    assert enhanced['O_1'] == 99.0
    assert enhanced['open_1'] == 99.0
    assert enhanced['Open_1'] == 99.0
    assert enhanced['close_2'] == 103.0
    assert enhanced['Close_2'] == 103.0
    print("✓ Shifted columns tests passed")
    
    # Test 5: Integration - RealTest-style to PhotonTest evaluation
    print("\n5. Testing integration...")
    realtest_expr = 'Open > Close[1] and High > low and Volume > 50000'  # Use 'and' for clarity
    
    # Normalize
    normalized_expr = normalize_expression(realtest_expr)
    expected = 'O > C[1] and H > L and V > 50000'
    assert normalized_expr == expected
    print(f"   Normalized expression: {normalized_expr}")
    
    # For evaluation, we need to convert [1] notation to _1 notation
    # This would normally be done by the expression evaluator in the real system
    eval_expr = normalized_expr.replace('C[1]', 'C_1')
    print(f"   Evaluation expression: {eval_expr}")
    
    # Create context
    context = {
        'O': 105.0,
        'H': 110.0,
        'L': 95.0,
        'C': 103.0,
        'C_1': 101.0,  # Close[1] becomes C_1
        'V': 75000
    }
    
    # Enhance with synonyms
    enhanced_context = create_context_with_synonyms(context)
    
    # Evaluate (should be True: 105 > 101 and 110 > 95 and 75000 > 50000)
    result = eval(eval_expr, {"__builtins__": {}}, enhanced_context)
    assert result == True
    print("✓ Integration tests passed")
    
    # Test 6: Backwards compatibility
    print("\n6. Testing backwards compatibility...")
    photontest_expr = 'O > C and H > L and V > 1000'
    normalized = normalize_expression(photontest_expr)
    assert normalized == photontest_expr  # Should remain unchanged
    
    context = {'O': 100.0, 'C': 95.0, 'H': 105.0, 'L': 90.0, 'V': 2000}
    enhanced_context = create_context_with_synonyms(context)
    result = eval(normalized, {"__builtins__": {}}, enhanced_context)
    assert result == True
    print("✓ Backwards compatibility tests passed")
    
    print("\n🎉 All column mapping tests passed! System is working correctly.")
    return True


if __name__ == "__main__":
    try:
        success = run_tests()
        exit(0 if success else 1)
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        exit(1)
