#include "FileDialog.h"

#import <AppKit/AppKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

namespace FileDialog {
namespace {
NSArray<UTType *> *Types(const char *extensions) {
    auto *const types = [NSMutableArray array];
    for (NSString *extension in [[NSString stringWithUTF8String:extensions] componentsSeparatedByString:@";"]) {
        if (auto *const type = [UTType typeWithFilenameExtension:extension]) [types addObject:type];
    }
    return types;
}

void Show(NSSavePanel *panel, OnPick callback) {
    [panel beginWithCompletionHandler:[callback = std::move(callback), panel](NSModalResponse response) {
        if (response == NSModalResponseOK && panel.URL) callback(std::filesystem::path{panel.URL.fileSystemRepresentation});
    }];
}
} // namespace

void ShowOpen(const char *extensions, OnPick callback, bool directories) {
    auto *const panel = [NSOpenPanel openPanel];
    panel.allowedContentTypes = Types(extensions);
    panel.canChooseDirectories = directories;
    Show(panel, std::move(callback));
}

static NSSavePanel *SavePanel(const char *extensions, const std::filesystem::path &default_path) {
    auto *const panel = [NSSavePanel savePanel];
    if (extensions) panel.allowedContentTypes = Types(extensions);
    if (default_path.has_parent_path()) panel.directoryURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:default_path.parent_path().c_str()]];
    panel.nameFieldStringValue = [NSString stringWithUTF8String:default_path.filename().c_str()];
    panel.canCreateDirectories = YES;
    panel.extensionHidden = NO;
    return panel;
}

void ShowSave(const char *extensions, const std::filesystem::path &default_path, OnPick callback) {
    Show(SavePanel(extensions, default_path), std::move(callback));
}

void ShowSaveUsd(std::function<void(const std::filesystem::path &, uint32_t)> callback) {
    auto *panel = SavePanel("usda;usdc;usdz", "scene.usdc");
    auto *preview = [NSButton checkboxWithTitle:@"Include USD Preview Surface fallback" target:nil action:nil];
    auto *size = [[NSPopUpButton alloc] initWithFrame:NSZeroRect pullsDown:NO];
    for (int n = 256; n <= 4096; n *= 2) {
        [size addItemWithTitle:[NSString stringWithFormat:@"%d × %d", n, n]];
        size.lastItem.tag = n;
    }
    [size selectItemWithTag:1024];
    auto *row = [NSStackView stackViewWithViews:@[ [NSTextField labelWithString:@"Bake resolution per tile"], size ]];
    [size bind:NSEnabledBinding toObject:preview withKeyPath:@"state" options:nil];
    auto *options = [NSStackView stackViewWithViews:@[ preview, row ]];
    options.orientation = NSUserInterfaceLayoutOrientationVertical;
    options.alignment = NSLayoutAttributeLeading;
    options.edgeInsets = NSEdgeInsetsMake(8, 12, 8, 12);
    [options setFrameSize:options.fittingSize];
    panel.accessoryView = options;
    Show(panel, [callback = std::move(callback), preview, size](const auto &path) {
        callback(path, preview.state == NSControlStateValueOn ? uint32_t(size.selectedTag) : 0u);
    });
}

void ShowPickFolder(OnPick callback) {
    auto *const panel = [NSOpenPanel openPanel];
    panel.canCreateDirectories = YES;
    panel.canChooseFiles = NO;
    panel.canChooseDirectories = YES;
    Show(panel, std::move(callback));
}

bool ConfirmReplace(const std::filesystem::path &path, std::span<const std::string> problems) {
    auto *alert = [NSAlert new];
    alert.messageText = [NSString stringWithFormat:@"Replace “%@” with this export?", [NSString stringWithUTF8String:path.filename().c_str()]];
    auto *details = [NSMutableString string];
    for (const auto &problem : problems) [details appendFormat:@"• %s\n", problem.c_str()];
    alert.informativeText = details;
    [alert addButtonWithTitle:@"Cancel"].keyEquivalent = @"\r";
    [alert addButtonWithTitle:@"Replace"].hasDestructiveAction = YES;
    return [alert runModal] == NSAlertSecondButtonReturn;
}
} // namespace FileDialog
