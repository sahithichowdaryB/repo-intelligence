import 'package:flutter/material.dart';

import 'screens/connect_screen.dart';

void main() {
  runApp(const RepoIntelligenceApp());
}

class RepoIntelligenceApp extends StatelessWidget {
  const RepoIntelligenceApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Repo Intelligence',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.indigo),
        useMaterial3: true,
      ),
      home: const ConnectScreen(),
    );
  }
}
