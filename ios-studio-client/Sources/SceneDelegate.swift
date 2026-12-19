import UIKit

final class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(
        _ scene: UIScene,
        willConnectTo session: UISceneSession,
        options connectionOptions: UIScene.ConnectionOptions
    ) {
        guard let windowScene = scene as? UIWindowScene else { return }
        let window = UIWindow(windowScene: windowScene)
        let navigation = UINavigationController(rootViewController: ConnectionViewController())
        navigation.setNavigationBarHidden(true, animated: false)
        navigation.navigationBar.tintColor = StudioPalette.accent
        window.rootViewController = navigation
        window.backgroundColor = StudioPalette.background
        window.makeKeyAndVisible()
        self.window = window
    }
}
