import 'package:flutter_test/flutter_test.dart';
import 'package:repo_intelligence_ui/services/api_client.dart';

void main() {
  test('normalizeBaseUrl fixes missing slashes', () {
    expect(normalizeBaseUrl('http:localhost:8002'), 'http://localhost:8002');
    expect(normalizeBaseUrl('localhost:8002'), 'http://localhost:8002');
    expect(normalizeBaseUrl('http://localhost:8002/'), 'http://localhost:8002');
  });
}
