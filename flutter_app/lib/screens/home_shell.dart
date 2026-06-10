import 'package:flutter/material.dart';

import 'ask_screen.dart';
import 'connect_screen.dart';
import 'index_screen.dart';

class HomeShell extends StatefulWidget {
  const HomeShell({
    super.key,
    required this.baseUrl,
    required this.repoPath,
  });

  final String baseUrl;
  final String repoPath;

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _tab = 0;

  @override
  Widget build(BuildContext context) {
    final pages = [
      IndexScreen(baseUrl: widget.baseUrl, repoPath: widget.repoPath),
      AskScreen(baseUrl: widget.baseUrl, repoPath: widget.repoPath),
    ];

    return Scaffold(
      appBar: AppBar(
        title: const Text('Repo Intelligence'),
        actions: [
          IconButton(
            tooltip: 'Change connection',
            icon: const Icon(Icons.settings),
            onPressed: () {
              Navigator.of(context).pushReplacement(
                MaterialPageRoute(builder: (_) => const ConnectScreen()),
              );
            },
          ),
        ],
      ),
      body: pages[_tab],
      bottomNavigationBar: NavigationBar(
        selectedIndex: _tab,
        onDestinationSelected: (i) => setState(() => _tab = i),
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.storage_outlined),
            selectedIcon: Icon(Icons.storage),
            label: 'Index',
          ),
          NavigationDestination(
            icon: Icon(Icons.chat_bubble_outline),
            selectedIcon: Icon(Icons.chat_bubble),
            label: 'Ask',
          ),
        ],
      ),
    );
  }
}
