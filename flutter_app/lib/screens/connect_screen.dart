import 'package:flutter/material.dart';

import '../services/api_client.dart' show ApiClient, normalizeBaseUrl;
import '../services/settings_service.dart';
import 'home_shell.dart';

class ConnectScreen extends StatefulWidget {
  const ConnectScreen({super.key});

  @override
  State<ConnectScreen> createState() => _ConnectScreenState();
}

class _ConnectScreenState extends State<ConnectScreen> {
  final _settings = SettingsService();
  final _baseUrlController = TextEditingController();
  final _repoPathController = TextEditingController();
  bool _loading = false;
  String? _error;

  @override
  void initState() {
    super.initState();
    _loadSaved();
  }

  Future<void> _loadSaved() async {
    final baseUrl = await _settings.getBaseUrl();
    final repoPath = await _settings.getRepoPath();
    if (!mounted) return;
    _baseUrlController.text = baseUrl;
    if (repoPath != null) _repoPathController.text = repoPath;
  }

  @override
  void dispose() {
    _baseUrlController.dispose();
    _repoPathController.dispose();
    super.dispose();
  }

  Future<void> _connect() async {
    final baseUrl = normalizeBaseUrl(_baseUrlController.text);
    final repoPath = _repoPathController.text.trim();

    if (baseUrl.isEmpty || repoPath.isEmpty) {
      setState(() => _error = 'API URL and repo path are required.');
      return;
    }

    setState(() {
      _loading = true;
      _error = null;
    });

    try {
      await ApiClient(baseUrl: baseUrl).checkHealth();
      await _settings.saveConnection(baseUrl: baseUrl, repoPath: repoPath);
      if (!mounted) return;
      Navigator.of(context).pushReplacement(
        MaterialPageRoute(
          builder: (_) => HomeShell(baseUrl: baseUrl, repoPath: repoPath),
        ),
      );
    } catch (e) {
      setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Connect')),
      body: ListView(
        padding: const EdgeInsets.all(24),
        children: [
          Text(
            'Repo Intelligence',
            style: Theme.of(context).textTheme.headlineSmall,
          ),
          const SizedBox(height: 8),
          Text(
            'Point the app at your API server and a repository to index.',
            style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                  color: Theme.of(context).colorScheme.onSurfaceVariant,
                ),
          ),
          const SizedBox(height: 32),
          TextField(
            controller: _baseUrlController,
            decoration: const InputDecoration(
              labelText: 'API base URL',
              hintText: 'http://localhost:8002',
              border: OutlineInputBorder(),
            ),
            keyboardType: TextInputType.url,
            textInputAction: TextInputAction.next,
          ),
          const SizedBox(height: 16),
          TextField(
            controller: _repoPathController,
            decoration: const InputDecoration(
              labelText: 'Repository path',
              hintText: 'sample_repo or /abs/path/to/repo',
              border: OutlineInputBorder(),
            ),
            textInputAction: TextInputAction.done,
            onSubmitted: (_) => _connect(),
          ),
          if (_error != null) ...[
            const SizedBox(height: 16),
            Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
          ],
          const SizedBox(height: 24),
          FilledButton.icon(
            onPressed: _loading ? null : _connect,
            icon: _loading
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.link),
            label: Text(_loading ? 'Connecting…' : 'Connect'),
          ),
        ],
      ),
    );
  }
}
