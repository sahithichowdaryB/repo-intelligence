import 'package:flutter/material.dart';

import '../services/api_client.dart';
import 'answer_screen.dart';

class AskScreen extends StatefulWidget {
  const AskScreen({
    super.key,
    required this.baseUrl,
    required this.repoPath,
  });

  final String baseUrl;
  final String repoPath;

  @override
  State<AskScreen> createState() => _AskScreenState();
}

class _AskScreenState extends State<AskScreen> {
  final _questionController = TextEditingController();
  bool _loading = false;
  bool _preferLlm = false;
  String? _error;

  @override
  void dispose() {
    _questionController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    final question = _questionController.text.trim();
    if (question.isEmpty) {
      setState(() => _error = 'Enter a question.');
      return;
    }

    setState(() {
      _loading = true;
      _error = null;
    });

    try {
      final response = await ApiClient(baseUrl: widget.baseUrl).ask(
        question: question,
        repoPath: widget.repoPath,
        preferLlm: _preferLlm,
      );
      if (!mounted) return;
      await Navigator.of(context).push(
        MaterialPageRoute(
          builder: (_) => AnswerScreen(response: response),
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
    return ListView(
      padding: const EdgeInsets.all(24),
      children: [
        Text('Ask', style: Theme.of(context).textTheme.headlineSmall),
        const SizedBox(height: 8),
        Text(
          'Ask a natural-language question about the indexed repository.',
          style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
        ),
        const SizedBox(height: 24),
        TextField(
          controller: _questionController,
          decoration: const InputDecoration(
            labelText: 'Question',
            hintText: 'Where is JWT validation implemented?',
            border: OutlineInputBorder(),
          ),
          maxLines: 4,
          textInputAction: TextInputAction.newline,
        ),
        const SizedBox(height: 12),
        SwitchListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text('Prefer LLM'),
          subtitle: const Text('Force Claude/Cursor when configured'),
          value: _preferLlm,
          onChanged: _loading ? null : (v) => setState(() => _preferLlm = v),
        ),
        if (_error != null) ...[
          const SizedBox(height: 8),
          Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
        ],
        const SizedBox(height: 16),
        FilledButton.icon(
          onPressed: _loading ? null : _submit,
          icon: _loading
              ? const SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
              : const Icon(Icons.send),
          label: Text(_loading ? 'Asking…' : 'Ask'),
        ),
        const SizedBox(height: 24),
        const _ExampleChips(),
      ],
    );
  }
}

class _ExampleChips extends StatelessWidget {
  const _ExampleChips();

  static const _examples = [
    'Where is JWT validated?',
    'What does validate_jwt do?',
    'Explain the authentication flow',
  ];

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text('Examples', style: Theme.of(context).textTheme.titleSmall),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          runSpacing: 8,
          children: _examples
              .map(
                (q) => ActionChip(
                  label: Text(q),
                  onPressed: () {
                    final state = context.findAncestorStateOfType<_AskScreenState>();
                    state?._questionController.text = q;
                  },
                ),
              )
              .toList(),
        ),
      ],
    );
  }
}
