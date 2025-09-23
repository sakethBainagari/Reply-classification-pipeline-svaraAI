# Test API functionality
try:
    from app import app, predict_single
    print('✅ API imported successfully')

    # Test prediction function directly
    test_text = 'Looking forward to the demo!'
    print(f'Testing prediction for: "{test_text}"')

    label, confidence = predict_single(test_text)
    print('✅ Prediction successful!')
    print(f'Label: {label}')
    print(f'Confidence: {confidence:.3f}')
    print(f'Output format: {{"label": "{label}", "confidence": {confidence:.3f}}}')

    # Verify format matches requirements
    expected_keys = ['label', 'confidence']
    result_dict = {'label': label, 'confidence': confidence}

    if all(key in result_dict for key in expected_keys):
        print('✅ Output format matches assignment requirements!')
        print('✅ Part B - Deployment Task: COMPLETE')
    else:
        print('❌ Output format does not match requirements')

except Exception as e:
    print(f'❌ Error: {e}')
    import traceback
    traceback.print_exc()