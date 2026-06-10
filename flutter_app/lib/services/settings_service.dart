import 'package:shared_preferences/shared_preferences.dart';

class SettingsService {
  static const _baseUrlKey = 'api_base_url';
  static const _repoPathKey = 'repo_path';
  static const defaultBaseUrl = 'http://localhost:8002';

  Future<String> getBaseUrl() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString(_baseUrlKey) ?? defaultBaseUrl;
  }

  Future<String?> getRepoPath() async {
    final prefs = await SharedPreferences.getInstance();
    return prefs.getString(_repoPathKey);
  }

  Future<void> saveConnection({
    required String baseUrl,
    required String repoPath,
  }) async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_baseUrlKey, baseUrl.trim());
    await prefs.setString(_repoPathKey, repoPath.trim());
  }
}
