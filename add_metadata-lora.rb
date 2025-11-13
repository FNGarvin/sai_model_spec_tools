#!/usr/bin/env ruby
#
# Author: FNGarvin
# License: MIT
#
# Description:
#   Adds metadata to a .safetensors file specified within a JSON config file.
#   Features optional, auto-encoded thumbnails with on-the-fly conversion
#   for non-jpeg images via ImageMagick.
#
# Usage:
#   ruby add_metadata.rb /path/to/your/metadata.json
#

require 'json'
require 'fileutils'
require 'pathname'
require 'base64'
require 'rbconfig'
require 'tempfile'

def process_thumbnail(metadata, metadata_path_str)
  return metadata unless metadata.key?("thumbnail_filename")

  puts "-> Thumbnail processing requested."
  thumb_path_str = metadata.delete("thumbnail_filename")
  full_thumb_path = File.expand_path(thumb_path_str, File.dirname(metadata_path_str))

  unless File.exist?(full_thumb_path)
    puts "   - Warning: Thumbnail file not found at '#{full_thumb_path}'. Skipping."
    return metadata
  end

  path_to_encode = full_thumb_path
  temp_file = nil

  begin
    # Convert to JPEG if necessary
    unless ['.jpg', '.jpeg'].include?(File.extname(full_thumb_path).downcase)
      puts "   - Non-JPEG thumbnail detected. Converting with ImageMagick..."
      temp_file = Tempfile.new(['thumbnail', '.jpg'])
      temp_jpg_path = temp_file.path
      
      # --- Close the file to release the lock for ImageMagick ---
      temp_file.close

      is_windows = (RbConfig::CONFIG['host_os'] =~ /mswin|mingw|cygwin/)
      convert_command = is_windows ? 'magick' : 'convert'
      
      # Using an array with system() is safer for paths with spaces
      success = system(convert_command, full_thumb_path, temp_jpg_path)

      if success
        puts "   - Conversion successful."
        path_to_encode = temp_jpg_path
      else
        puts "   - Warning: ImageMagick conversion failed. Skipping thumbnail."
        return metadata
      end
    end

    # Encode the file
    base64_data = Base64.strict_encode64(File.binread(path_to_encode))
    metadata["modelspec.thumbnail"] = "data:image/jpeg;base64,#{base64_data}"
    puts "   - Thumbnail image encoded successfully."

  rescue => e
    puts "   - Warning: Failed to read or encode thumbnail file. #{e.message}"
  ensure
    # --- Ensure temp file is always unlinked (deleted) ---
    temp_file.unlink if temp_file
  end

  metadata
end

def main
  # 1. Get and Validate JSON Path
  metadata_path_str = ARGV[0]
  if metadata_path_str.nil?
    puts "Usage: #{$0} /path/to/metadata.json"
    exit 1
  end
  unless File.exist?(metadata_path_str)
    puts "Error: Metadata JSON file not found at '#{metadata_path_str}'"
    exit 1
  end

  # 2. Load and Process Metadata from JSON
  puts "-> Loading metadata from '#{File.basename(metadata_path_str)}'..."
  new_metadata = JSON.parse(File.read(metadata_path_str))

  original_path_str = new_metadata.delete("target_model_path")
  unless original_path_str
    puts "Error: JSON file must contain the 'target_model_path' key."
    exit 1
  end
  unless File.exist?(original_path_str)
    puts "Error: Target model specified in JSON not found at '#{original_path_str}'"
    exit 1
  end

  if new_metadata.key?("trigger_words")
    triggers = new_metadata.delete("trigger_words")
    if triggers.is_a?(Array) && !triggers.empty?
      new_metadata["ss_activation_tags"] = triggers.join(", ")
      puts "   - Found and processed trigger words: #{new_metadata['ss_activation_tags']}"
    end
  end
  
  new_metadata = process_thumbnail(new_metadata, metadata_path_str)

  # 3. Define File Paths
  original_path = Pathname.new(File.expand_path(original_path_str))
  parent_dir = original_path.dirname.parent
  backup_dir = parent_dir.join('pre-metadata-update')
  source_path = backup_dir.join(original_path.basename)

  # 4. Move Original to Backup
  begin
    puts "-> Creating backup directory: '#{backup_dir}'..."
    FileUtils.mkdir_p(backup_dir)
    puts "-> Moving original file to backup location..."
    FileUtils.mv(original_path.to_s, source_path.to_s)
    puts "   - Original is now at: #{source_path}"
  rescue => e
    puts "Error: Could not move original file. Halting. Details: #{e.message}"
    exit 1
  end

  # 5. Read, Modify, and Write Back
  begin
    puts "Processing '#{source_path.basename}'..."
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
        buffer_size = 4 * 1024 * 1024
        while (buffer = input_file.read(buffer_size))
          output_file.write(buffer)
        end
      end
    end
    puts "\nSuccess! New file written to original location:\n#{original_path}"
  rescue => e
    puts "\nAn error occurred: #{e.message}"
    File.delete(original_path.to_s) if File.exist?(original_path.to_s)
    puts "\nIMPORTANT: Original file is safe in backup directory:\n#{source_path}"
    exit 1
  end
end

if __FILE__ == $0
  main
end

# END OF add_metadata.rb
