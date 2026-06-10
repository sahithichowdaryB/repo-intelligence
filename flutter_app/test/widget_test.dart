import 'package:flutter_test/flutter_test.dart';
import 'package:repo_intelligence_ui/main.dart';

void main() {
  testWidgets('shows connect screen', (tester) async {
    await tester.pumpWidget(const RepoIntelligenceApp());
    expect(find.text('API base URL'), findsOneWidget);
    expect(find.text('Repository path'), findsOneWidget);
  });
}
