// Export model geometry and the bone order used by captured player poses.
using System.Reflection;
using System.Text.Json;
using SteamDatabase.ValvePak;
using ValveResourceFormat.IO;
using ValveResourceFormat.ResourceTypes;
using ValveResourceFormat.Serialization.KeyValues;

if (args.Length != 3)
{
    throw new ArgumentException("Usage: AssetExporter <game/csgo> <model-list.json> <output-directory>");
}

var gamePath = Path.GetFullPath(args[0]);
var outputPath = Path.GetFullPath(args[2]);
Directory.CreateDirectory(Path.Combine(outputPath, "assets"));
var names = JsonSerializer.Deserialize<string[]>(File.ReadAllText(args[1]))!;
var models = new List<object>();

using var package = new Package();
package.Read(Path.Combine(gamePath, "pak01_dir.vpk"));
using var loader = new GameFileLoader(package, Path.Combine(gamePath, "pak01_dir.vpk"));
loader.FindAndLoadSearchPaths(Path.Combine(gamePath, "gameinfo.gi"));
var exporter = new GltfModelExporter(loader) { ExportAnimations = true, ExportMaterials = false, ProgressReporter = new Progress<string>(Console.WriteLine) };
// Retain every skeleton joint without exporting animation tracks or textures.
exporter.AnimationFilter.Add("unused");

foreach (var name in names)
{
    Console.WriteLine($"Exporting {name}");
    using var resource = loader.LoadFileCompiled(name)
        ?? throw new FileNotFoundException($"Model not found in the game installation: {name}");
    var model = (Model)resource.DataBlock!;
    var meshMasks = model.Data.GetUnsignedIntegerArray("m_refMeshGroupMasks");
    var filename = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(name)))[..12] + ".gltf";
    exporter.Export(resource, Path.Combine(outputPath, "assets", filename));
    models.Add(new {
        source_path = name,
        asset_file = filename,
        bones = model.Skeleton.Bones.Select(bone => bone.Name).ToArray(),
        groups = model.GetMeshGroups(),
        meshes = model.GetEmbeddedMeshes().Select(mesh => new {
            name = mesh.Name,
            mesh_index = mesh.MeshIndex,
            group_mask = mesh.MeshIndex >= 0 && mesh.MeshIndex < meshMasks.Length ? meshMasks[mesh.MeshIndex] : 0UL
        }).ToArray()
    });
}

var options = new JsonSerializerOptions { WriteIndented = true };
File.WriteAllText(Path.Combine(outputPath, "models.json"), JsonSerializer.Serialize(models, options) + "\n");
var version = typeof(Model).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()!.InformationalVersion;
File.WriteAllText(Path.Combine(outputPath, "exporter.json"), JsonSerializer.Serialize(new { valveresourceformat = version }, options) + "\n");
