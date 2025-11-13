#!/usr/bin/env ruby
#
# Author: FNGarvin
# License: MIT
#
# Description:
#   Adds SAI Model Specification metadata to an existing .safetensors file.
#   It moves the original file to a relative backup location ('../pre-metadata-update'),
#   then writes the modified file back to the original path.
#
# Usage:
#   ruby add_metadata.rb /path/to/your/model.safetensors
#

require 'json'
require 'fileutils'
require 'pathname'

def main
  # Load thumbnail data from external file
  thumbnail_path = File.join(__dir__, 'dreamshaper8.b64')
  unless File.exist?(thumbnail_path)
    puts "Error: Thumbnail file not found at '#{thumbnail_path}'"
    puts "Please ensure 'dreamshaper8.b64' is in the same directory as the script."
    exit 1
  end

  base64_data = File.read(thumbnail_path).gsub(/\s+/, '')
  thumbnail_string = "data:image/jpeg;base64,#{base64_data}"

  new_metadata = {
    "modelspec.architecture" => "stable-diffusion-v1-5",
    "modelspec.title" => "DreamShaper 8",
    "modelspec.author" => "Lykon",
    "modelspec.description" =>
      "lykon/dreamshaper-8 is a Stable Diffusion model that has been fine-tuned on runwayml/stable-diffusion-v1-5. Version 8 focuses on improving what V7 started. Might be harder to do photorealism compared to realism focused models, as it might be hard to do anime compared to anime focused models, but it can do both pretty well if you're skilled enough. Check the examples!",
    "modelspec.date" => "2023-08-23",
    "modelspec.resolution" => "512x512",
    "modelspec.license" => "CreativeML Open RAIL++-M License",
    "modelspec.thumbnail" => thumbnail_string
  }

  # 1. Define Paths
  original_path_str = ARGV[0]
  if original_path_str.nil?
    puts "Usage: #{$0} /path/to/your/model.safetensors"
    exit 1
  end

  unless File.exist?(original_path_str)
    puts "Error: Input file not found at '#{original_path_str}'"
    exit 1
  end
  
  # --- Calculate backup directory relative to the input file ---
  original_path = Pathname.new(File.expand_path(original_path_str))
  parent_dir = original_path.dirname.parent
  backup_dir = parent_dir.join('pre-metadata-update')
  source_path = backup_dir.join(original_path.basename)

  # 2. Move Original to Backup
  begin
    puts "-> Creating backup directory if it doesn't exist at '#{backup_dir}'..."
    FileUtils.mkdir_p(backup_dir)

    puts "-> Moving original file to backup location..."
    FileUtils.mv(original_path.to_s, source_path.to_s)
    puts "   - Original is now at: #{source_path}"
  rescue => e
    puts "Error: Could not move original file to backup. Halting operation."
    puts "   - Details: #{e.message}"
    exit 1
  end

  # 3. Read, Modify, and Write Back to Original Path
  begin
    puts "Processing '#{source_path.basename}' from backup location..."
    File.open(source_path.to_s, 'rb') do |input_file|
      old_meta_len_bytes = input_file.read(8)
      old_meta_len = old_meta_len_bytes.unpack('Q<').first
      old_meta_json = input_file.read(old_meta_len)
      current_metadata = JSON.parse(old_meta_json)

      puts "-> Augmenting metadata..."
      current_metadata['__metadata__'] ||= {}
      current_metadata['__metadata__'].merge!(new_metadata)

      new_meta_json = JSON.generate(current_metadata)
      new_meta_len_bytes = [new_meta_json.bytesize].pack('Q<')

      File.open(original_path.to_s, 'wb') do |output_file|
        output_file.write(new_meta_len_bytes)
        output_file.write(new_meta_json)

        puts "-> Copying tensor data..."
        buffer_size = 4 * 1024 * 1024 # 4MB buffer
        while (buffer = input_file.read(buffer_size))
          output_file.write(buffer)
        end
      end
    end
    puts "\nSuccess! New file written to original location:\n#{original_path}"
  rescue => e
    puts "\nAn error occurred during processing: #{e.message}"
    File.delete(original_path.to_s) if File.exist?(original_path.to_s)
    puts "\nIMPORTANT: The original file is safe in the backup directory:"
    puts source_path
    exit 1
  end
end

if __FILE__ == $0
  main
end

# END OF add_metadata.rb
